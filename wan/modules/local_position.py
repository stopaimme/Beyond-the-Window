"""Rotary positions for the bounded sink/recent cache of direct memory.

The last query position saturates at pmax - 1. Recent keys end at the same
position, while fixed sink keys start at zero. Recurrent state has no RoPE slots.
"""


def local_window_positions(current_start_frame, query_frames, recent_frames, pmax):
    if current_start_frame < 0 or query_frames <= 0 or recent_frames < 0 or pmax <= 0:
        raise ValueError('Invalid local-window frame geometry')
    end = min(current_start_frame + query_frames, pmax)
    return dict(q_start=end - query_frames, q_last=end - 1,
                local_start=end - recent_frames if recent_frames else end - 1,
                local_end=end - 1, sink_start=0)
