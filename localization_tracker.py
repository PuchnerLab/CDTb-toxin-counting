"""
Trace-building (tracking) for single-molecule localizations.

This module provides two tracking strategies:

1. build_traces:
   Greedy linking with frame buckets + spatial grid search.
   This is the default sparse-scene tracker and is intended to preserve the
   original MATLAB-style greedy logic while avoiding a full forward scan.

2. build_traces_dense:
   Active-trace assignment with Hungarian matching.
   This is more appropriate when many localizations coexist in nearby frames.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.optimize import linear_sum_assignment


@dataclass
class Traces:
    xtraces: List[np.ndarray]
    ytraces: List[np.ndarray]
    frametraces: List[np.ndarray]
    indtraces: List[np.ndarray]
    intensitytraces: List[np.ndarray]
    heighttraces: List[np.ndarray]
    widthtraces: List[np.ndarray]
    bgtraces: List[np.ndarray]
    areatraces: List[np.ndarray]
    trace_ids: np.ndarray  # per-localization trace ID, -1 for unassigned
    candidate_stats: Dict[str, int] | None = None
    candidate_ambiguities: List[Dict[str, object]] | None = None


@dataclass
class _GreedyTrace:
    x: List[float]
    y: List[float]
    frame: List[int]
    indices: List[int]
    intensity: List[int]
    height: List[int]
    width: List[int]
    bg: List[int]
    area: List[int]
    last_x: float
    last_y: float
    last_frame: int
    last_length: int
    last_intensity: float
    last_height: float
    last_width: float
    last_bg: float
    last_area: float


@dataclass
class _ActiveTrace:
    x: List[float] = field(default_factory=list)
    y: List[float] = field(default_factory=list)
    frame: List[int] = field(default_factory=list)
    indices: List[int] = field(default_factory=list)
    intensity: List[int] = field(default_factory=list)
    height: List[int] = field(default_factory=list)
    width: List[int] = field(default_factory=list)
    bg: List[int] = field(default_factory=list)
    area: List[int] = field(default_factory=list)
    last_x: float = 0.0
    last_y: float = 0.0
    last_frame: int = -1
    last_length: int = 1
    last_intensity: float = 0.0
    last_height: float = 0.0
    last_width: float = 0.0
    last_bg: float = 0.0
    last_area: float = 0.0

    def append(
        self,
        x_value: float,
        y_value: float,
        frame_value: int,
        loc_index: int,
        length_value: int,
        intensity_value: float,
        height_value: float,
        width_value: float,
        bg_value: float,
        area_value: float,
    ) -> None:
        self.x.append(float(x_value))
        self.y.append(float(y_value))
        self.frame.append(int(frame_value))
        self.indices.append(int(loc_index))
        self.intensity.append(float(intensity_value))
        self.height.append(float(height_value))
        self.width.append(float(width_value))
        self.bg.append(float(bg_value))
        self.area.append(float(area_value))
        self.last_x = float(x_value)
        self.last_y = float(y_value)
        self.last_frame = int(frame_value)
        self.last_length = int(length_value)
        self.last_intensity = float(intensity_value)
        self.last_height = float(height_value)
        self.last_width = float(width_value)
        self.last_bg = float(bg_value)
        self.last_area = float(area_value)


def _validate_inputs(x, y, frame, length, intensity, height, width,
                     bg, area, linkingdistance, maxdarktime):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    frame = np.asarray(frame, dtype=np.int64)
    length = np.asarray(length, dtype=np.int64)
    intensity = np.asarray(intensity, dtype=np.float64)
    height = np.asarray(height, dtype=np.float64)
    width = np.asarray(width, dtype=np.float64)
    bg = np.asarray(bg, dtype=np.float64)
    area = np.asarray(area, dtype=np.float64)

    if not (x.ndim == y.ndim == frame.ndim == length.ndim == 1):
        raise ValueError("x, y, frame, and length must all be 1D arrays")
    if not (x.shape == y.shape == frame.shape == length.shape):
        raise ValueError("x, y, frame, and length must all have the same shape")
    if linkingdistance <= 0:
        raise ValueError("linkingdistance must be positive")
    if maxdarktime < 1:
        raise ValueError("maxdarktime must be at least 1")

    return x, y, frame, length, intensity, height, width, bg, area


def _filter_and_finalize_traces(
    trace_buffer: List[_GreedyTrace | _ActiveTrace],
    n_localizations: int,
    min_trace_length: int,
    candidate_stats: Dict[str, int] | None = None,
    candidate_ambiguities: List[Dict[str, object]] | None = None,
) -> Traces:
    xtraces: List[np.ndarray] = []
    ytraces: List[np.ndarray] = []
    frametraces: List[np.ndarray] = []
    indtraces: List[np.ndarray] = []
    intensitytraces: List[np.ndarray] = []
    heighttraces: List[np.ndarray] = []
    widthtraces: List[np.ndarray] = []
    bgtraces: List[np.ndarray] = []
    areatraces: List[np.ndarray] = []
    trace_ids = np.full(n_localizations, -1, dtype=np.int64)

    kept_trace_id = 0
    for trace in trace_buffer:
        if len(trace.indices) < min_trace_length:
            continue

        xs = np.asarray(trace.x, dtype=np.float64)
        ys = np.asarray(trace.y, dtype=np.float64)
        fs = np.asarray(trace.frame, dtype=np.int64)
        inds = np.asarray(trace.indices, dtype=np.int64)
        ints = np.asarray(trace.intensity, dtype=np.float64)
        heights = np.asarray(trace.height, dtype=np.float64)
        widths = np.asarray(trace.width, dtype=np.float64)
        bgs = np.asarray(trace.bg, dtype=np.float64)
        areas = np.asarray(trace.area, dtype=np.float64)

        xtraces.append(xs)
        ytraces.append(ys)
        frametraces.append(fs)
        indtraces.append(inds)
        intensitytraces.append(ints)
        heighttraces.append(heights)
        widthtraces.append(widths)
        bgtraces.append(bgs)
        areatraces.append(areas)
        trace_ids[inds] = kept_trace_id
        kept_trace_id += 1

    return Traces(
        xtraces=xtraces,
        ytraces=ytraces,
        frametraces=frametraces,
        indtraces=indtraces,
        intensitytraces = intensitytraces,
        heighttraces = heighttraces,
        widthtraces = widthtraces,
        bgtraces = bgtraces,
        areatraces = areatraces,
        trace_ids=trace_ids,
        candidate_stats=candidate_stats,
        candidate_ambiguities=candidate_ambiguities,
    )


def build_traces(
    mlist: pd.DataFrame,
    linkingdistance: float = 3,
    maxdarktime: int = 5,
    min_trace_length: int = 1,
    collect_candidate_stats: bool = False,
    candidate_selection: str = "nearest",
) -> Traces:
    """
    Track localizations using frame bucketing and spatial hashing.

    candidate_selection:
        "greedy"  -> keep the first valid candidate in the first valid future frame.
        "nearest" -> keep the nearest valid candidate in the first valid future frame.

    collect_candidate_stats:
        If true, record how often a trace-end has multiple valid candidates in
        the first future frame that contains any valid candidates.
    """
    x = mlist['xc']
    y = mlist['yc']
    frame = mlist['frame']
    length = mlist['length']
    intensity = mlist['intensity']
    height = mlist['height']
    width = mlist['width']
    bg = mlist['bg']
    area = mlist['area']

    x, y, frame, length, intensity, height, width, bg, area = _validate_inputs(x,
                                                                               y,
                                                                               frame,
                                                                               length, 
                                                                               intensity, 
                                                                               height, 
                                                                               width, 
                                                                               bg, 
                                                                               area, 
                                                                               linkingdistance, 
                                                                               maxdarktime)
    if candidate_selection not in {"greedy", "nearest"}:
        raise ValueError("candidate_selection must be either 'greedy' or 'nearest'")

    n_locs = x.size
    if n_locs == 0:
        return Traces([], [], [], [], np.empty(0, dtype=np.int64))

    indices = np.arange(n_locs)
    order = np.lexsort((indices, frame))
    x_sorted = x[order]
    y_sorted = y[order]
    frame_sorted = frame[order]
    length_sorted = length[order]
    indices_sorted = indices[order]
    intensity_sorted = intensity[order]
    height_sorted = height[order]
    width_sorted = width[order]
    bg_sorted = bg[order]
    area_sorted = area[order]

    def cell_key(x_value: float, y_value: float) -> Tuple[int, int]:
        return (
            int(np.floor(x_value / linkingdistance)),
            int(np.floor(y_value / linkingdistance)),
        )

    # build the frame and spatial bucket
    frame_grid: Dict[int, Dict[Tuple[int, int], List[int]]] = {}
    for idx in range(n_locs):
        frame_value = int(frame_sorted[idx])
        frame_grid.setdefault(frame_value, {}).setdefault(
            cell_key(x_sorted[idx], y_sorted[idx]),
            [],
        ).append(idx)

    consumed = np.zeros(n_locs, dtype=bool)
    trace_buffer: List[_GreedyTrace] = []
    candidate_stats: Dict[str, int] | None = None
    candidate_ambiguities: List[Dict[str, object]] | None = None
    if collect_candidate_stats:
        candidate_stats = {
            "trace_steps_evaluated": 0,
            "steps_with_candidates": 0,
            "steps_with_multiple_candidates": 0,
            "total_valid_candidates": 0,
            "max_valid_candidates_in_step": 0,
        }
        candidate_ambiguities = []

    # start building traces
    for seed_idx in range(n_locs):
        if consumed[seed_idx]:
            continue

        consumed[seed_idx] = True
        current = _GreedyTrace(
            x=[x_sorted[seed_idx]],
            y=[y_sorted[seed_idx]],
            frame=[frame_sorted[seed_idx]],
            indices=[indices_sorted[seed_idx]],
            intensity=[intensity_sorted[seed_idx]],
            height=[height_sorted[seed_idx]],
            width=[width_sorted[seed_idx]],
            bg=[bg_sorted[seed_idx]],
            area=[area_sorted[seed_idx]],
            last_x=x_sorted[seed_idx],
            last_y=y_sorted[seed_idx],
            last_frame=frame_sorted[seed_idx],
            last_length=length_sorted[seed_idx],
            last_intensity=intensity_sorted[seed_idx],
            last_height=height_sorted[seed_idx],
            last_width=width_sorted[seed_idx],
            last_bg=bg_sorted[seed_idx],
            last_area=area_sorted[seed_idx]
        )

        while True:
            trace_end_frame = current.last_frame + current.last_length - 1  # current frame
            cell_x, cell_y = cell_key(current.last_x, current.last_y)  # current spatial bucket

            selected_match_idx = None
            selected_match_frame = None
            valid_candidate_count = 0
            valid_candidate_ids = [] if candidate_ambiguities is not None else None
            valid_candidate_frames = [] if candidate_ambiguities is not None else None

            if candidate_stats is not None:
                candidate_stats["trace_steps_evaluated"] += 1

            # Search valid future frames for candidates
            for next_frame in range(trace_end_frame + 1, trace_end_frame + maxdarktime):
                frame_cells = frame_grid.get(next_frame)
                if frame_cells is None:
                    continue

                frame_candidate_count = 0
                frame_candidate_ids = [] if valid_candidate_ids is not None else None
                frame_candidate_frames = [] if valid_candidate_frames is not None else None
                frame_selected_idx = None
                frame_selected_dist_sq = np.inf

                # Search neighbor spatial buckets for candidates
                for dx_cell in (-1, 0, 1):
                    for dy_cell in (-1, 0, 1):
                        bucket = frame_cells.get((cell_x + dx_cell, cell_y + dy_cell))
                        if not bucket:
                            continue

                        for candidate_idx in bucket:
                            if consumed[candidate_idx]:
                                continue

                            dx = x_sorted[candidate_idx] - current.last_x
                            dy = y_sorted[candidate_idx] - current.last_y
                            dist_sq = dx * dx + dy * dy
                            if dist_sq > linkingdistance * linkingdistance:
                                continue
                            
                            # pick the valid candidate
                            frame_candidate_count += 1
                            if frame_candidate_ids is not None:
                                frame_candidate_ids.append(indices_sorted[candidate_idx])
                                frame_candidate_frames.append(frame_sorted[candidate_idx])

                            if candidate_selection == "nearest":
                                if frame_selected_idx is None or dist_sq < frame_selected_dist_sq:
                                    frame_selected_idx = candidate_idx
                                    frame_selected_dist_sq = dist_sq
                            elif frame_selected_idx is None or candidate_idx < frame_selected_idx:
                                frame_selected_idx = candidate_idx

                if frame_candidate_count > 0:
                    selected_match_idx = frame_selected_idx
                    selected_match_frame = next_frame
                    valid_candidate_count = frame_candidate_count
                    valid_candidate_ids = frame_candidate_ids
                    valid_candidate_frames = frame_candidate_frames
                    break
            
            # record ambiguity statistics
            if candidate_stats is not None:
                if valid_candidate_count > 0:
                    candidate_stats["steps_with_candidates"] += 1
                    candidate_stats["total_valid_candidates"] += valid_candidate_count
                    candidate_stats["max_valid_candidates_in_step"] = max(
                        candidate_stats["max_valid_candidates_in_step"],
                        valid_candidate_count,
                    )
                if valid_candidate_count >= 2:
                    candidate_stats["steps_with_multiple_candidates"] += 1
                    if candidate_ambiguities is not None:
                        candidate_ambiguities.append(
                            {
                                "trace_end_loc_id": current.indices[-1],
                                "trace_end_frame": current.last_frame,
                                "candidate_frame": selected_match_frame,
                                "candidate_count": valid_candidate_count,
                                "candidate_loc_ids": valid_candidate_ids,
                                "candidate_frames": valid_candidate_frames,
                            }
                        )

            if selected_match_idx is None:
                break

            consumed[selected_match_idx] = True
            current.x.append(x_sorted[selected_match_idx])
            current.y.append(y_sorted[selected_match_idx])
            current.frame.append(frame_sorted[selected_match_idx])
            current.indices.append(indices_sorted[selected_match_idx])
            current.intensity.append(intensity_sorted[selected_match_idx])
            current.height.append(height_sorted[selected_match_idx])
            current.width.append(width_sorted[selected_match_idx])
            current.bg.append(bg_sorted[selected_match_idx])
            current.area.append(area_sorted[selected_match_idx])
            current.last_x = x_sorted[selected_match_idx]
            current.last_y = y_sorted[selected_match_idx]
            current.last_frame = frame_sorted[selected_match_idx]
            current.last_length = length_sorted[selected_match_idx]
            current.last_intensity = intensity_sorted[selected_match_idx]
            current.last_height = height_sorted[selected_match_idx]
            current.last_width = width_sorted[selected_match_idx]
            current.last_bg = bg_sorted[selected_match_idx]
            current.last_area = area_sorted[selected_match_idx]

        trace_buffer.append(current)

    return _filter_and_finalize_traces(
        trace_buffer=trace_buffer,
        n_localizations=n_locs,
        min_trace_length=min_trace_length,
        candidate_stats=candidate_stats,
        candidate_ambiguities=candidate_ambiguities,
    )


def build_traces_dense(
    x: np.ndarray,
    y: np.ndarray,
    frame: np.ndarray,
    length: np.ndarray,
    intensity: np.ndarray,
    height: np.ndarray,
    width: np.ndarray,
    bg: np.ndarray,
    area: np.ndarray,
    linkingdistance: float = 3,
    maxdarktime: int = 5,
    min_trace_length: int = 1,
) -> Traces:
    """
    Track localizations using active-trace assignment with Hungarian matching.

    This strategy is intended for denser scenes where many detections may be
    simultaneously plausible. At each frame, active trace endpoints are matched
    to current detections using a gated cost matrix.
    """

    x, y, frame, length, intensity, height, width, bg, area =  _validate_inputs(x, y,
                                                                                frame, length, 
                                                                                intensity, 
                                                                                height, width,
                                                                                bg, area,
                                                                                linkingdistance, 
                                                                                maxdarktime)
    
    n_locs = x.size
    if n_locs == 0:
        return Traces([], [], [], [], np.empty(0, dtype=np.int64))

    indices = np.arange(n_locs)
    order = np.lexsort((indices, frame))

    x_sorted = x[order]
    y_sorted = y[order]
    frame_sorted = frame[order]
    length_sorted = length[order]
    intensity_sorted = intensity[order]
    height_sorted = height[order]
    width_sorted = width[order]
    bg_sorted = bg[order]
    area_sorted = area[order]
    indices_sorted = indices[order]

    unique_frames, frame_starts = np.unique(frame_sorted, return_index=True)
    frame_stops = np.r_[frame_starts[1:], n_locs]
    linkingdistance_sq = linkingdistance * linkingdistance
    invalid_cost = 1.0e12

    active_traces: List[_ActiveTrace] = []
    finished_traces: List[_ActiveTrace] = []

    def retire_stale_traces(current_frame: int) -> None:
        nonlocal active_traces
        still_active: List[_ActiveTrace] = []
        for trace in active_traces:
            trace_end_frame = trace.last_frame + trace.last_length - 1
            if current_frame - trace_end_frame >= maxdarktime:
                finished_traces.append(trace)
            else:
                still_active.append(trace)
        active_traces = still_active

    def start_new_trace(local_idx: int) -> None:
        trace = _ActiveTrace()
        trace.append(
            x_value=x_sorted[local_idx],
            y_value=y_sorted[local_idx],
            frame_value=frame_sorted[local_idx],
            loc_index=indices_sorted[local_idx],
            length_value=length_sorted[local_idx],
            intensity_value=intensity_sorted[local_idx],
            height_value=height_sorted[local_idx],
            width_value=width_sorted[local_idx],
            bg_value=bg_sorted[local_idx],
            area_value=area_sorted[local_idx],
        )
        active_traces.append(trace)

    for current_frame, start, stop in zip(unique_frames, frame_starts, frame_stops):
        retire_stale_traces(current_frame)

        frame_indices = np.arange(start, stop)
        frame_x = x_sorted[start:stop]
        frame_y = y_sorted[start:stop]
        n_det = stop - start

        if not active_traces:
            for local_idx in frame_indices:
                start_new_trace(local_idx)
            continue

        n_active = len(active_traces)
        cost_matrix = np.full((n_active, n_det), invalid_cost)

        for row_idx, trace in enumerate(active_traces):
            trace_end_frame = trace.last_frame + trace.last_length - 1
            frame_gap = current_frame - trace_end_frame
            if frame_gap <= 0 or frame_gap >= maxdarktime:
                continue

            dx = frame_x - trace.last_x
            dy = frame_y - trace.last_y
            dist_sq = dx * dx + dy * dy
            valid = dist_sq <= linkingdistance_sq
            if np.any(valid):
                cost_matrix[row_idx, valid] = dist_sq[valid] + 1.0e-6 * frame_gap

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        matched_detections = np.zeros(n_det, dtype=bool)

        for row_idx, col_idx in zip(row_ind, col_ind):
            if cost_matrix[row_idx, col_idx] >= invalid_cost:
                continue

            local_idx = frame_indices[col_idx]
            active_traces[row_idx].append(
                x_value=x_sorted[local_idx],
                y_value=y_sorted[local_idx],
                frame_value=frame_sorted[local_idx],
                loc_index=indices_sorted[local_idx],
                length_value=length_sorted[local_idx],
                intensity_value=intensity_sorted[local_idx],
                height_value = height_sorted[local_idx],
                width_value = width_sorted[local_idx],
                bg_value = bg_sorted[local_idx],
                area_value = area_sorted[local_idx],
            )
            matched_detections[col_idx] = True

        for col_idx, matched in enumerate(matched_detections):
            if not matched:
                start_new_trace(frame_indices[col_idx])

    finished_traces.extend(active_traces)
    return _filter_and_finalize_traces(
        trace_buffer=finished_traces,
        n_localizations=n_locs,
        min_trace_length=min_trace_length,
    )


def track_localizations(
    mlist: pd.DataFrame,
    linkingdistance: float,
    maxdarktime: int,
    min_trace_length: int = 1,
    x_col_name: str = "x",
    y_col_name: str = "y",
    frame_col_name: str = "frame",
    length_col_name: str = "length",
    intensity_col_name: str = "intensity",
    height_col_name: str = 'height',
    width_col_name: str = 'width',
    bg_col_name: str = 'bg',
    area_col_name: str = 'area',
    dense: bool = False,
    collect_candidate_stats: bool = False,
    candidate_selection: str = "nearest",
) -> Tuple[pd.DataFrame, Traces]:
    
    required = [x_col_name, y_col_name, frame_col_name, length_col_name]
    missing = [c for c in required if c not in mlist.columns]
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {missing}")

    if dense:
        traces = build_traces_dense(
            x=mlist[x_col_name].to_numpy(dtype=np.float64),
            y=mlist[y_col_name].to_numpy(dtype=np.float64),
            frame=mlist[frame_col_name].to_numpy(dtype=np.int64),
            length=mlist[length_col_name].to_numpy(dtype=np.int64),
            intensity=mlist[intensity_col_name].to_numpy(dtype=np.float64),
            height=mlist[height_col_name].to_numpy(dtype=np.float64),
            width=mlist[width_col_name].to_numpy(dtype=np.float64),
            bg=mlist[bg_col_name].to_numpy(dtype=np.float64),
            area=mlist[area_col_name].to_numpy(dtype=np.float64),
            linkingdistance=linkingdistance,
            maxdarktime=maxdarktime,
            min_trace_length=min_trace_length,
        )
    else:
        traces = build_traces(
            x=mlist[x_col_name].to_numpy(dtype=np.float64),
            y=mlist[y_col_name].to_numpy(dtype=np.float64),
            frame=mlist[frame_col_name].to_numpy(dtype=np.int64),
            length=mlist[length_col_name].to_numpy(dtype=np.int64),
            intensity=mlist[intensity_col_name].to_numpy(dtype=np.float64),
            height=mlist[height_col_name].to_numpy(dtype=np.float64),
            width=mlist[width_col_name].to_numpy(dtype=np.float64),
            bg=mlist[bg_col_name].to_numpy(dtype=np.float64),
            area=mlist[area_col_name].to_numpy(dtype=np.float64),
            linkingdistance=linkingdistance,
            maxdarktime=maxdarktime,
            min_trace_length=min_trace_length,
            collect_candidate_stats=collect_candidate_stats,
            candidate_selection=candidate_selection,
        )

    mlist_tracked = mlist.copy()
    mlist_tracked["trace_id"] = traces.trace_ids
    print(f"Detected traces >= {min_trace_length} steps: {len(traces.xtraces)}")
    if traces.candidate_ambiguities is not None:
        print(f"Ambiguous steps: {len(traces.candidate_ambiguities)}")
    if traces.candidate_stats is not None:
        print("Candidate stats:")
        for key, value in traces.candidate_stats.items():
            print(f"  {key}: {value}")    
    return mlist_tracked, traces


def plot_traces(
    traces: Traces,
    save_path: Path | str | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))

    for xs, ys in zip(traces.xtraces, traces.ytraces):
        ax.plot(xs*0.16, -ys*0.16, linewidth=0.5)

    ax.set_xlabel("x (um)")
    ax.set_ylabel("y (um, inverted)")
    ax.set_title("Traces")
    ax.set_aspect("equal")
    ax.set_xlim(0, 256*0.16)
    ax.set_ylim(-256*0.16, -512*0.16)

    if save_path is not None:
        save_path = Path(save_path)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    else:
        fig.savefig('44.svg')
        plt.show()


if __name__ == "__main__":
    try:
        from .insight3_bin_reader import load_insight3_bin
    except ImportError:
        from insight3_bin_reader import load_insight3_bin

    mlist, info = load_insight3_bin("data_test/movie_0017_list.bin")

    linkingdistance = 3
    maxdarktime = 5
    min_trace_length = 1

    tracked_mlist, traces = track_localizations(
        mlist=mlist,
        linkingdistance=linkingdistance,
        maxdarktime=maxdarktime,
        min_trace_length=min_trace_length,
        collect_candidate_stats=True,
        candidate_selection='nearest'
    )

    # plot_traces(traces)

    # out_csv = "data_test/movie_0017_tracked_nearest.csv"
    # tracked_mlist.to_csv(out_csv, index=False)
    # print(f"Tracked mlist printed to {out_csv}")






