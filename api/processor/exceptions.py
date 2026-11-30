"""Custom exceptions for cleanaudio processor."""


class ProcessorError(Exception):
    """Base exception for processor errors."""
    pass


class NoAudioLeft(ProcessorError):
    """Raised when the processed audio is completely silent or empty."""
    pass


class NoAudioStreamError(ProcessorError):
    """Raised when the input file contains no audio streams."""
    pass


class DurationExceededError(ProcessorError):
    """Raised when the input file exceeds the maximum allowed duration (1500 seconds / 25 minutes)."""
    pass


class InvalidInputFormatError(ProcessorError):
    """Raised when the input file format is not supported."""
    pass
