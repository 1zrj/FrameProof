from frameproof_api.services.pipeline.asr import AsrClient, OpenAICompatibleAsrClient
from frameproof_api.services.pipeline.dhash import (
    compute_dhash,
    hamming_distance,
    is_near_duplicate,
)
from frameproof_api.services.pipeline.ffmpeg import (
    AudioChunk,
    ExtractedFrame,
    build_keyframe_filter,
    extract_keyframes,
    parse_showinfo_timestamps,
    probe_duration_ms,
    split_audio_chunks,
)
from frameproof_api.services.pipeline.ocr import OcrEngine, RapidOcrEngine
from frameproof_api.services.pipeline.video_context import (
    FramePart,
    SegmentDraft,
    TranscriptPart,
    VideoContextBuilder,
    merge_to_segments,
)

__all__ = [
    "AsrClient",
    "OpenAICompatibleAsrClient",
    "AudioChunk",
    "ExtractedFrame",
    "FramePart",
    "OcrEngine",
    "RapidOcrEngine",
    "SegmentDraft",
    "TranscriptPart",
    "VideoContextBuilder",
    "build_keyframe_filter",
    "compute_dhash",
    "extract_keyframes",
    "hamming_distance",
    "is_near_duplicate",
    "merge_to_segments",
    "parse_showinfo_timestamps",
    "probe_duration_ms",
    "split_audio_chunks",
]
