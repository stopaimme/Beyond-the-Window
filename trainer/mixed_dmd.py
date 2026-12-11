"""Episode-level A/B mixing over the existing DMD model, optimizers and visualizer."""

import copy
import gc
import json
import os
from pathlib import Path
import random
import time

import numpy as np
from omegaconf import OmegaConf
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, StateDictType, FullStateDictConfig, FullOptimStateDictConfig
import wandb

from trainer.distillation import Trainer
from utils.dataset import TwoTextDataset
from utils.mira_dataset import MiraLatentDataset, ShardedCursor, file_digest, iteration_roles
from utils.mixed_dmd import validate_config, synchronized_choice, feasible_nk, choose_nk, gt_prefix_rollout, release_episode
from utils.training_memory import offload_training_activations


from utils.checkpoint_compat import normalize_memory_checkpoint

def rng_state():
    numpy = np.random.get_state()
    return dict(python=random.getstate(), numpy=(numpy[0], numpy[1].tolist(), *numpy[2:]),
                cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state['python'])
    numpy = state['numpy']
    np.random.set_state((numpy[0], np.array(numpy[1], dtype=np.uint32), *numpy[2:]))
    torch.set_rng_state(state['cpu'].cpu())
    if state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'].cpu())


def full_optimizer(model, optimizer):
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT,
            FullStateDictConfig(rank0_only=True, offload_to_cpu=True),
            FullOptimStateDictConfig(rank0_only=True, offload_to_cpu=True)):
        return FSDP.optim_state_dict(model, optimizer)


def restore_optimizer(model, optimizer, state, lr):
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT,
            FullStateDictConfig(rank0_only=False, offload_to_cpu=True),
            FullOptimStateDictConfig(rank0_only=False, offload_to_cpu=True)):
        local = FSDP.optim_state_dict_to_load(model, optimizer, state)
    optimizer.load_state_dict(local)
    for group in optimizer.param_groups:
        group['lr'] = lr


class MixedDMDTrainer(Trainer):
    def __init__(self, config):
        self.options = validate_config(config)
        self.mira = MiraLatentDataset(self.options['latent_root'], self.options['caption_csv'],
            spatial_shape=config.image_or_video_shape[-2:], min_frames=1)
        # Choose exactly one resume file; parent must not independently select another.
        resume = self.find_latest_checkpoint(config.logdir) if config.get('auto_resume', True) else None
        resume = resume or config.get('lora_ckpt')
        checkpoint = None
        if resume:
            checkpoint = normalize_memory_checkpoint(torch.load(resume, map_location='cpu', weights_only=True, mmap=True))
            if not checkpoint.get('mixed_dmd') or checkpoint['mixed_dmd'].get('boundary') != 'ready':
                raise ValueError('Resume requires a mixed-DMD episode-boundary checkpoint, not an old long LoRA')
            saved_mode = checkpoint['mixed_dmd']['contract']['config'].get('train_recache_mode', 'full')
            if saved_mode != config.train_recache_mode:
                raise ValueError('Mixed-DMD train_recache_mode mismatch; use a new logdir and start from the full base')
            config.lora_ckpt = str(resume)
        config.auto_resume = False
        super().__init__(config)
        if checkpoint is None:
            self.step = 0
        self.schedule_rng = random.Random(config.seed + 19283)
        self.a_rng = random.Random(config.seed + 49157)
        self.a_cursor = ShardedCursor(len(self.mira), config.seed + 701, dist.get_rank(), self.world_size)
        self.b_dataset = TwoTextDataset(config.data_path, config.switch_prompt_path)
        self.b_cursor = ShardedCursor(len(self.b_dataset), config.seed + 702, dist.get_rank(), self.world_size)
        self.dataloader = self._b_batches()
        self.active_branch = None
        self.counts = dict(a_rounds=0, a_samples=0, b_episodes=0, a_updates=0, b_updates=0, a_g=0, a_c=0, b_g=0, b_c=0)
        self._save_due, self._vis_due = False, False
        self.contract = self._contract()
        contracts = [None] * self.world_size
        dist.all_gather_object(contracts, self.contract)
        if any(c != self.contract for c in contracts):
            raise ValueError('Dataset/config mismatch between ranks')
        if checkpoint is not None:
            self._restore_mixed(checkpoint)
        if self.is_main_process:
            print('[MIRA intersection]', self.mira.stats, flush=True)
            print('[MixedDMD] At each boundary choose one A accumulated update or one complete B episode. '
                  f'A probability={self.options["a_probability"]}; selection ratio is NOT update/sample ratio. '
                  f'Memory write_policy={getattr(self.state_memory, "write_policy", "disabled")}; '
                  f'train_recache_mode={self.config.train_recache_mode}. B is never interrupted by A; '
                  'save/visualization wait for its completion.', flush=True)
        del checkpoint

    def _contract(self):
        operational = {'logdir', 'wandb_save_dir', 'wandb_key', 'wandb_entity', 'wandb_project', 'config_name',
                       'disable_wandb', 'use_one_logger', 'auto_resume', 'lora_ckpt', 'no_save', 'no_visualize',
                       'max_iters', 'max_checkpoints', 'vis_interval', 'log_iters', 'memory_profile', 'gc_interval',
                       'vis_interactive'}
        cfg = {k: v for k, v in OmegaConf.to_container(self.config, resolve=True).items() if k not in operational}
        base = Path(self.config.generator_ckpt).stat()
        return dict(version=1, config=cfg, world_size=self.world_size, mira=self.mira.fingerprint,
            base=dict(size=base.st_size, mtime_ns=base.st_mtime_ns),
            b_prompts=file_digest(self.config.data_path), b_switch=file_digest(self.config.switch_prompt_path),
            gradient_policy='detached_rollout_bounded_writer_v1', cadence='per_branch_optimizer_steps',
            b_tail='partial_accumulation_normalized_per_role_singleton_critic')

    def _b_batches(self):
        while True:
            item = self.b_dataset[self.b_cursor.next()]
            yield dict(prompts=[item['prompts']], switch_prompts=[item['switch_prompts']])

    def _restore_mixed(self, checkpoint):
        state = checkpoint['mixed_dmd']
        saved_contract = copy.deepcopy(state['contract'])
        current_contract = copy.deepcopy(self.contract)
        for contract in (saved_contract, current_contract):
            if isinstance(contract.get('config'), dict):
                contract['config'].setdefault('train_recache_mode', 'full')
        if saved_contract != current_contract or state.get('boundary') != 'ready':
            raise ValueError('Mixed-DMD checkpoint/config/dataset mismatch')
        has_memory = getattr(self, 'state_memory', None) is not None
        if not has_memory and any(k in checkpoint for k in ('state_memory', 'encoder_optimizer')):
            raise ValueError('Cannot restore a memory checkpoint into local_kv_only training')
        required = ('generator_optimizer', 'critic_optimizer') + (('encoder_optimizer',) if has_memory else ())
        for key in required:
            if key not in checkpoint:
                raise ValueError(f'Mixed resume is missing {key}')
        restore_optimizer(self.model.generator, self.generator_optimizer, checkpoint['generator_optimizer'], self.config.lr)
        restore_optimizer(self.model.fake_score, self.critic_optimizer, checkpoint['critic_optimizer'], self.config.lr_critic)
        if has_memory:
            self.encoder_optimizer.load_state_dict(checkpoint['encoder_optimizer'])
            self.state_memory.configure_optimizer_lrs(self.encoder_optimizer, self.config.lr)
        self.counts = dict(state['counts'])
        self.schedule_rng.setstate(state['schedule_rng'])
        self.a_rng.setstate(state['a_rng'])
        rank_state = state['ranks'][dist.get_rank()]
        self.a_cursor.load_state_dict(rank_state['a_cursor'])
        self.b_cursor.load_state_dict(rank_state['b_cursor'])
        restore_rng(rank_state['rng'])
        self.streaming_active = False
        release_episode(self.streaming_model)

    def _sample_a(self):
        # Each rank retries in lockstep; no rank silently changes prefill length.
        for _ in range(self.options.get('max_data_retries', 32)):
            record, latent, error = None, None, None
            try:
                record, latent = self.mira.open_sample(self.a_cursor.next())
                if not feasible_nk(latent.shape[1], self.options):
                    error = f'no feasible N/K with required target: {record["latent"]}'
            except Exception as exc:
                error = str(exc)
            valid = torch.tensor(int(error is None), device=self.device)
            dist.all_reduce(valid, op=dist.ReduceOp.MIN)
            if valid.item():
                n, k = choose_nk(latent.shape[1], self.options, self.a_rng, self.device)
                prefix = None
                error = None
                try:
                    prefix = self.mira.prefix(latent, n).to(device=self.device, dtype=self.dtype)
                except Exception as exc:
                    error = str(exc)
                valid = torch.tensor(int(error is None), device=self.device)
                dist.all_reduce(valid, op=dist.ReduceOp.MIN)
                if valid.item():
                    return record, prefix, n, k
            print(f'[MIRA rank={dist.get_rank()}] synchronized retry: {error or "another rank rejected its sample"}', flush=True)
        raise RuntimeError('Too many invalid/short MIRA samples; inspect data before training')

    @offload_training_activations
    def _a_microstep(self, train_generator, divisor):
        self.model.eval()
        record, prefix, n, k = self._sample_a()
        prompts = [record['prompt']]
        fm_options = self.options.get('gt_fm', {})
        fm_enabled = bool(fm_options.get('enabled', False))
        target, weight, target_status = None, 0.0, 0
        if train_generator and fm_enabled:
            from utils.gt_flow_matching import fm_weight, load_gt_target
            weight = fm_weight(fm_options, k, max(self.options['k_choices']))
            if weight > 0:
                target, target_status = load_gt_target(self.mira, record, n + 18 * k, 18, self.device, self.dtype)
        with torch.no_grad():
            conditional = self.model.text_encoder(text_prompts=prompts)
            if not getattr(self, 'unconditional_dict', None):
                self.unconditional_dict = self.model.text_encoder(text_prompts=[self.config.negative_prompt])
        try:
            extra = {'capture_target_history': True} if target is not None else {}
            chunk, info = gt_prefix_rollout(self.streaming_model, prefix, k, conditional, self.unconditional_dict,
                prompts, self.options['history_grad_frames'], requires_grad=train_generator, **extra)
            results = {}
            for role in (('G', 'C') if train_generator else ('C',)):
                loss, logs = (self.streaming_model.compute_generator_loss(chunk, info) if role == 'G'
                              else self.streaming_model.compute_critic_loss(chunk.detach(), info))
                fm_metrics = {}
                if role == 'G' and fm_enabled:
                    raw_fm = loss.new_zeros(())
                    if target is not None:
                        from utils.gt_flow_matching import gt_flow_matching_loss
                        raw_fm = gt_flow_matching_loss(self.streaming_model.inference_pipeline,
                            info.pop('target_history'), target, info['chunk_start_frame'], conditional)
                    fm_metrics = dict(dmd_loss=float(loss.detach()), gt_fm_loss=float(raw_fm.detach()),
                        gt_fm_weight=weight, gt_fm_weighted=float((weight * raw_fm).detach()),
                        gt_fm_applied=int(target is not None), gt_fm_k_positive=int(k > 0),
                        gt_fm_skipped_short=int(target_status == 1), gt_fm_skipped_invalid=int(target_status == 2))
                    loss = loss + weight * raw_fm
                # Both objectives share historical writer graphs; use a single G backward.
                (loss / divisor).backward()
                result = {'loss': float(loss.detach()), 'n': n, 'k': k, 'target_start': info['chunk_start_frame'],
                          'writer_history_frames': info['history_grad_frames'] if role == 'G' else 0, **fm_metrics}
                if 'dmdtrain_gradient_norm' in logs:
                    result['dmd_grad'] = float(logs['dmdtrain_gradient_norm'].detach())
                results[role] = result
            self.counts['a_samples'] += 1
            return results
        finally:
            release_episode(self.streaming_model)

    @offload_training_activations
    def _b_backward(self, role, divisor):
        if not self.streaming_active or not self.streaming_model.can_generate_more():
            raise RuntimeError('B may only start at an episode boundary, never inside G/C accumulation')
        self.model.eval()
        switched = self.streaming_model.state['has_switched']
        chunk, info = self.streaming_model.generate_next_chunk(requires_grad=role == 'G')
        loss, logs = (self.streaming_model.compute_generator_loss(chunk, info) if role == 'G'
                      else self.streaming_model.compute_critic_loss(chunk, info))
        (loss / divisor).backward()
        switch_frame = self.streaming_model.state['conditional_info']['switch_info']['switch_frame_index']
        result = {'loss': float(loss.detach()), 'target_start': info['chunk_start_frame'],
                  'switch': int(not switched and self.streaming_model.state['has_switched']),
                  'post_switch': int(self.streaming_model.state['has_switched']),
                  'switch_distance': max(0, info['chunk_start_frame'] - switch_frame)}
        if 'dmdtrain_gradient_norm' in logs:
            result['dmd_grad'] = float(logs['dmdtrain_gradient_norm'].detach())
        return result

    def _remaining_b(self):
        state = self.streaming_model.state
        if state['previous_frames'] is None:
            return 1 + max(0, (state['temp_max_length'] - 21) // 18)
        return max(0, (state['temp_max_length'] - state['current_length']) // 18)

    def _iteration(self, branch):
        cadence = self.counts[f'{branch.lower()}_updates']
        train_generator = cadence % self.config.dfake_gen_update_ratio == 0
        accumulation = self.gradient_accumulation_steps
        for optimizer in (self.generator_optimizer, self.encoder_optimizer, self.critic_optimizer):
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
        self.model.current_step = self.step
        bank = self.state_memory
        if bank is not None:
            bank.begin_diagnostics(False)
        results = {'G': [], 'C': []}
        if branch == 'A':
            for i in range(accumulation):
                self._accumulation_step = i
                self._mark_train_phase('mixed_A_microstep')
                for role, result in self._a_microstep(train_generator, accumulation).items():
                    results[role].append(result)
        else:
            roles = iteration_roles(self._remaining_b(), accumulation, train_generator)
            for i, role in enumerate(roles):
                self._accumulation_step = i
                self._mark_train_phase(f'mixed_B_{role}')
                results[role].append(self._b_backward(role, roles.count(role)))
        metrics = {}
        if results['G']:
            if bank is not None:
                self._sync_memory_gradients()
            metrics['generator_grad_norm'] = float(self.model.generator.clip_grad_norm_(self.max_grad_norm_generator))
            if bank is not None:
                metrics['memory_grad_norm'] = float(torch.nn.utils.clip_grad_norm_(bank.parameters(), self.options.get('memory_grad_clip', 1.0)))
            self.generator_optimizer.step()
            if self.encoder_optimizer is not None:
                self.encoder_optimizer.step()
        if results['C']:
            metrics['critic_grad_norm'] = float(self.model.fake_score.clip_grad_norm_(self.max_grad_norm_critic))
            self.critic_optimizer.step()
        for optimizer in (self.generator_optimizer, self.encoder_optimizer, self.critic_optimizer):
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
        # No autograd graph is carried across optimizer steps, even inside B.
        if bank is not None:
            bank.detach_state()
        self.streaming_model._clear_cache_gradients()
        self.step += 1
        self.counts[f'{branch.lower()}_updates'] += 1
        for role, rows in results.items():
            self.counts[f'{branch.lower()}_{role.lower()}'] += len(rows)
            if rows:
                for key in rows[0]:
                    metrics[f'{branch}/{role}/{key}'] = sum(row[key] for row in rows) / len(rows)
                metrics[f'{branch}/{role}/windows'] = len(rows)
        if branch == 'A' or not self.streaming_model.can_generate_more():
            self.counts['a_rounds' if branch == 'A' else 'b_episodes'] += 1
            release_episode(self.streaming_model)
            self.streaming_active = False
            self.active_branch = None
        return metrics

    def save(self):
        if self.active_branch is not None or self.streaming_active:
            raise RuntimeError('Mixed checkpoints are only valid between complete episodes')
        state = dict(generator_lora=self._gather_lora_state_dict(self.model.generator),
                     critic_lora=self._gather_lora_state_dict(self.model.fake_score), step=self.step,
                     generator_optimizer=full_optimizer(self.model.generator, self.generator_optimizer),
                     critic_optimizer=full_optimizer(self.model.fake_score, self.critic_optimizer))
        if self.state_memory is not None:
            state.update(state_memory=self.state_memory.state_dict(),
                         encoder_optimizer=self.encoder_optimizer.state_dict())
        if getattr(self.config, 'model_kwargs', {}).get('local_kv_only', False):
            state['local_kv_only'] = True
        local = dict(rng=rng_state(), a_cursor=self.a_cursor.state_dict(), b_cursor=self.b_cursor.state_dict())
        ranks = [None] * self.world_size
        dist.all_gather_object(ranks, local)
        state['mixed_dmd'] = dict(boundary='ready', contract=self.contract, counts=self.counts,
            schedule_rng=self.schedule_rng.getstate(), a_rng=self.a_rng.getstate(), ranks=ranks)
        error = [None]
        if self.is_main_process:
            directory = Path(self.output_path) / f'checkpoint_model_{self.step:06d}'
            temporary = directory / 'model.pt.tmp'
            try:
                directory.mkdir(parents=True, exist_ok=True)
                with temporary.open('wb') as stream:
                    torch.save(state, stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, directory / 'model.pt')
                self.cleanup_old_checkpoints(self.output_path, self.config.max_checkpoints)
            except Exception as exc:
                error[0] = str(exc)
            finally:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError as exc:
                    error[0] = error[0] or str(exc)
        dist.broadcast_object_list(error, src=0)
        if error[0]:
            raise RuntimeError(f'Checkpoint save failed: {error[0]}')
        if self.is_main_process:
            print(f'[MixedDMD] saved episode boundary at step {self.step}', flush=True)

    def train(self):
        last_save = self.step
        try:
            while self.step < self.config.max_iters or self.active_branch is not None:
                if self.active_branch is None:
                    draw = synchronized_choice(range(1000000), self.schedule_rng, self.device)
                    self.active_branch = 'A' if draw < self.options['a_probability'] * 1000000 else 'B'
                    if self.active_branch == 'B':
                        release_episode(self.streaming_model)
                        self.start_new_sequence()
                    if self.is_main_process:
                        print(f'[MixedDMD] new episode {self.active_branch} at step {self.step}', flush=True)
                branch, previous = self.active_branch, self.step
                begin = time.perf_counter()
                metrics = self._iteration(branch)
                values = torch.tensor([metrics[key] for key in sorted(metrics)], dtype=torch.float64, device=self.device)
                dist.all_reduce(values)
                metrics = {key: value / self.world_size for key, value in zip(sorted(metrics), values.tolist())}
                metrics.update({f'mixed/{key}': value for key, value in self.counts.items()})
                metrics['iteration_seconds'] = time.perf_counter() - begin
                self._save_due |= self.step // self.config.log_iters > previous // self.config.log_iters
                if self.vis_interval > 0:
                    self._vis_due |= self.step // self.vis_interval > previous // self.vis_interval
                if self.is_main_process:
                    Path(self.output_path).mkdir(parents=True, exist_ok=True)
                    with (Path(self.output_path) / 'metrics.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(step=self.step, branch=branch, **metrics)) + '\n')
                    if not self.disable_wandb:
                        wandb.log(metrics, step=self.step)
                    print(f'[MixedDMD] step={self.step} branch={branch} G={metrics.get(branch + "/G/loss")} C={metrics.get(branch + "/C/loss")}', flush=True)
                if self.active_branch is None:
                    if self._vis_due and not self.config.no_visualize:
                        saved = rng_state()
                        try:
                            self._visualize()
                        finally:
                            restore_rng(saved)
                            release_episode(self.streaming_model)
                    self._vis_due = False
                    if self._save_due and not self.config.no_save:
                        self.save()
                        last_save = self.step
                    self._save_due = False
                if self.step % self.config.gc_interval == 0:
                    gc.collect()
                    torch.cuda.empty_cache()
            if not self.config.no_save and last_save != self.step:
                self.save()
        finally:
            release_episode(self.streaming_model)
