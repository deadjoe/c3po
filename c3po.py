"""
C3PO - INFO File Conversion Tool

Features:
- Support for large files with automatic chunking and parallel processing
- Preserve document structure and formatting
- Content validation to ensure conversion quality
- Support for parallel processing of large files

Usage: python c3po.py input_file.info output_file.txt [options]

Arguments:
  --no-verify:                 Skip content validation
  --workers=N:                 Set number of worker threads
  --debug:                     Enable debug mode
  --log=LEVEL:                 Set log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
  --enable-semantic-markers:   Enable semantic marking feature (pure Python only)
  --engine=MODE:               auto (default) | native | python
  --rules=SPEC:                Comma separated rules, or 'all' or 'none'.
                               Rules: control_chars, empty_lines, headers,
                               menu, menu_items, separator
  --blank-lines=MODE:          drop (default) | keep - what to do with the
                               newline of a removed banner/separator line
  --stats:                     Print per rule removal statistics
  --stats-json=PATH:           Write statistics as JSON
"""

import os
import sys
import re
import time
import io
import logging
import shutil
import subprocess
import concurrent.futures
import traceback
import json
from collections import defaultdict
import math

# Check whether tqdm library is available
try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

# Version information
__version__ = "1.0.0"
__date__ = "2025-03-27"
__author__ = "C3PO Team"


RULE_NAMES = (
    'headers',
    'separator',
    'menu',
    'menu_items',
    'control_chars',
    'empty_lines',
)


def parse_rule_spec(spec):
    """Parse a rule specification into a set of enabled rule names.

    Accepts `all`, `none`, or a comma separated list where a leading `-`
    disables a single rule. An explicit list means exactly those rules, so
    `headers,control_chars` turns the other rules off. `all` and `none` are also
    accepted inside a list.

    Args:
        spec: rule specification string

    Returns:
        set or None: enabled rule names, or None for "all"

    Raises:
        ValueError: on an unknown rule name
    """
    names = set(RULE_NAMES)
    if spec is None:
        return None
    text = spec.strip()
    if not text or text == 'all':
        return None
    enabled = set()
    for part in text.split(','):
        part = part.strip()
        if not part:
            continue
        if part.startswith('-'):
            name = part[1:].strip()
            if name not in names:
                raise ValueError(f"unknown rule '{name}'")
            enabled.discard(name)
        elif part == 'all':
            enabled = set(names)
        elif part == 'none':
            enabled = set()
        else:
            if part not in names:
                raise ValueError(f"unknown rule '{part}'")
            enabled.add(part)
    return enabled


# ---------------------------------------------------------------------------
# Byte level rule engine
# ---------------------------------------------------------------------------
#
# The rules are defined *per paragraph* over raw bytes (see tools/oracle.py,
# which is the executable specification of that definition). Two properties of
# that definition cannot be expressed by the whole-file regexes this script
# used to run, so the Python path now applies them the same way:
#
#   * a paragraph is a run of text between two blank lines, and every line
#     based rule stops at the paragraph boundary. Applying them document wide
#     let `menu` swallow every paragraph after the one it matched in (the
#     regression test in tests/test_engine.py pins this down).
#   * the rules never decode. `str.decode(errors='replace')` rewrites invalid
#     UTF-8 into U+FFFD, which silently corrupts input that the native engine
#     passes through byte for byte. Working on bytes keeps the two in sync.
#
# The patterns below are byte patterns whose *scope* is one paragraph. They are
# deliberately not `re.MULTILINE` document patterns any more.

# Horizontal whitespace. `\n` is excluded so a pattern anchored with `^` can
# never step over a line break.
_LWS = rb"[ \t\r\x0b\x0c]"
# Every whitespace character, used for the strip() that precedes `menu_items`.
_WS = b" \t\n\r\x0b\x0c"

BYTE_RULE_PATTERNS = {
    # `***...***` anywhere on the line, the line itself is removed. The
    # trailing `(\n?)` captures the line break so `--blank-lines=keep` can put
    # it back instead of deleting the whole line.
    'headers': re.compile(
        rb"(?m)^" + _LWS + rb"*\*{3}[^\n]*\*{3}[^\n]*(\n?)"
    ),
    # A line made only of `-`, `=` and `_` (at least three of them). The look
    # ahead is what keeps `--- text` from matching: the separator has to fill
    # the line.
    'separator': re.compile(
        rb"(?m)^(?=" + _LWS + rb"*[-=_]{3,}" + _LWS + rb"*(?:\n|$))"
        + _LWS + rb"*[-=_]{3,}" + _LWS + rb"*(\n?)"
    ),
    # `[...menu...]` on a line of its own. Unlike the old document wide
    # pattern this stops at the end of the line, it never consumes the rest of
    # the paragraph; the paragraph is truncated at this point by the caller.
    'menu': re.compile(
        rb"(?m)^" + _LWS + rb"*\[[^\n]*menu[^\n]*\]" + _LWS + rb"*(?=\n|$)"
    ),
    # `menu_items` has no pattern: it is decided per paragraph in
    # `_clean_paragraph`, because the oracle tests whether the *whole*
    # paragraph starts with `[`.
    'menu_items': None,
    # C0 controls except \t \n \r, DEL, and the C1 block when it arrives as
    # UTF-8 (0xC2 0x80-0x9F).
    'control_chars': re.compile(rb"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]|\xc2[\x80-\x9f]"),
    # Three or more line breaks become exactly two.
    'empty_lines': re.compile(rb"\n{3,}"),
}


def _enabled_rules(rules):
    """Normalise a rule argument to a set of names, or None for "all".

    `parse_rule_spec` hands back a set (or None). `oracle.parse_rules` hands
    back a dict of booleans, and the tests compare the two paths against each
    other, so both spellings are accepted here.

    Args:
        rules: None, a set of names, or a {name: bool} mapping

    Returns:
        set or None: enabled rule names, or None for "all of them"
    """
    if rules is None:
        return None
    if isinstance(rules, dict):
        return {name for name, on in rules.items() if on}
    return set(rules)


def _bump(stats, key, amount=1):
    """Add to a per rule counter, when the caller asked for one"""
    if stats is not None:
        stats[key] = stats.get(key, 0) + amount


def _clean_paragraph(par, rules, keep_blank_lines=False, stats=None):
    """Apply the line scoped rules to one paragraph.

    Mirrors oracle.clean_paragraph: header/separator/menu lines are removed
    (optionally keeping their line break), a `menu` line also ends the
    paragraph, and a paragraph that starts with `[name]` is replaced by the
    name itself.

    Args:
        par: paragraph bytes, without the surrounding blank lines
        rules: set of enabled rule names, or None for all of them
        keep_blank_lines: keep the line break of a removed line
        stats: optional dict, filled with the number of removals per rule

    Returns:
        bytes: the cleaned paragraph
    """
    if not par:
        return par
    active = _enabled_rules(rules)
    # The line rules only run when one of them is enabled; that matches the
    # oracle, which skips the whole loop otherwise.
    if active is None or active & {'headers', 'separator', 'menu'}:
        enabled = active if active is not None else frozenset(BYTE_RULE_PATTERNS)
        # `--blank-lines=keep` puts the line break of a removed line back.
        replacement = rb"\1" if keep_blank_lines else b""
        if 'menu' in enabled:
            # A menu line ends the paragraph: everything from it onwards goes.
            # Truncating at the start of the line is what stops the rule from
            # eating the paragraphs that follow; the line break in front of the
            # menu line belongs to the line before it and stays, exactly as the
            # oracle's per line loop leaves it.
            cut = BYTE_RULE_PATTERNS['menu'].search(par)
            if cut is not None:
                par = par[:cut.start()]
                _bump(stats, 'menu')
        if 'headers' in enabled:
            par, removed = BYTE_RULE_PATTERNS['headers'].subn(replacement, par)
            _bump(stats, 'headers', removed)
        if 'separator' in enabled:
            par, removed = BYTE_RULE_PATTERNS['separator'].subn(replacement, par)
            _bump(stats, 'separator', removed)
    if active is None or 'menu_items' in active:
        # The *paragraph* has to start with `[`; a `[name]` that only starts a
        # line inside a longer paragraph is ordinary text.
        stripped = par.strip(_WS)
        if stripped.startswith(b"["):
            end = stripped.find(b"]", 1)
            if end > 1:
                par = stripped[1:end]
                _bump(stats, 'menu_items')
    return par


def clean_bytes(data, rules=None, keep_blank_lines=False, stats=None):
    """Clean raw bytes paragraph by paragraph.

    Byte for byte identical to oracle.convert(data, rules, keep_blank).

    Args:
        data: raw bytes
        rules: set of enabled rule names, or None for all of them
        keep_blank_lines: keep the line break of a removed line
        stats: optional dict, filled with the number of removals per rule

    Returns:
        bytes: cleaned data
    """
    if not data:
        return data
    active = _enabled_rules(rules)
    # Splitting on the blank line is what scopes every rule. A document that
    # holds no blank line at all is a single paragraph and takes the same path.
    if active is None or active & {
            'headers', 'separator', 'menu', 'menu_items'}:
        paragraphs = data.split(b"\n\n")
        if len(paragraphs) > 1:
            data = b"\n\n".join(
                _clean_paragraph(par, rules, keep_blank_lines, stats)
                for par in paragraphs
            )
        else:
            data = _clean_paragraph(
                paragraphs[0], rules, keep_blank_lines, stats)
    # Document wide rules. Both are safe across a paragraph boundary: neither
    # of them can pair a byte from one paragraph with one from the next, so
    # running them once here matches running them per paragraph.
    if active is None or 'control_chars' in active:
        data, removed = BYTE_RULE_PATTERNS['control_chars'].subn(b'', data)
        _bump(stats, 'control_chars', removed)
    return data


def collapse_blank_lines(data, stats=None):
    """Turn runs of three or more line breaks into exactly two.

    Kept apart from `clean_bytes` because it has to run once over the whole
    document: a run of line breaks can straddle the boundary between two
    parallel ranges, so doing it per range would leave some runs uncollapsed.
    That is also what the oracle does (oracle._collapse_blank_lines).

    Args:
        data: raw bytes
        stats: optional dict, filled with the number of removals

    Returns:
        bytes: data with every run of blank lines limited to one blank line
    """
    if not data:
        return data
    data, removed = BYTE_RULE_PATTERNS['empty_lines'].subn(b"\n\n", data)
    _bump(stats, 'empty_lines', removed)
    return data


def _decode(raw):
    """Decode a byte range the same way the reader does for whole files.

    Ranges are paragraph aligned, so a range boundary can never fall inside a
    multi byte UTF-8 sequence.
    """
    return raw.decode('utf-8', errors='replace')

class ErrorHandler:
    """Error handling class, provides unified error handling mechanism"""
    
    def __init__(self, log_manager):
        """Initialize error handler
        
        Args:
            log_manager: log manager instance
        """
        self.log = log_manager
    
    def handle_error(self, error, operation_name, fatal=False, return_value=None):
        """Handle error
        
        Args:
            error: exception object
            operation_name: operation name
            fatal: whether it is a fatal error
            return_value: value to return if not a fatal error
            
        Returns:
            if not a fatal error, returns return_value; otherwise throws an exception
        """
        error_msg = f"{operation_name} error: {str(error)}"
        
        if fatal:
            error_msg += f"\n{traceback.format_exc()}"
            self.log.error(error_msg)
            raise error
        else:
            self.log.warning(error_msg)
            return return_value
    
    def try_operation(self, operation, operation_name, args=None, kwargs=None, fatal=False, return_value=None):
        """Try to execute an operation, handle possible exceptions
        
        Args:
            operation: function to execute
            operation_name: operation name
            args: positional arguments
            kwargs: keyword arguments
            fatal: whether it is a fatal error
            return_value: value to return if not a fatal error
            
        Returns:
            operation result or return_value
        """
        args = args or ()
        kwargs = kwargs or {}
        
        try:
            return operation(*args, **kwargs)
        except Exception as e:
            return self.handle_error(e, operation_name, fatal, return_value)

class ConfigManager:
    """Configuration management class, responsible for managing all configuration parameters and regex patterns"""
    
    def __init__(self, config_file=None):
        """Initialize configuration manager
        
        Args:
            config_file: configuration file path (optional)
        """
        # Default configuration
        self.default_config = {
            'chunk_size': 1024 * 1024,  # 1MB
            'large_file_threshold': 10 * 1024 * 1024,  # 10MB
            'max_workers': None,  # default uses CPU core count
            'verify': True,  # content validation enabled by default
            'debug': False,  # Debug mode disabled by default
            'log_level': logging.INFO,  # default log level
            'enable_semantic_markers': False,  # semantic marking disabled by default
            'encoding': 'utf-8',  # default encoding
            'fallback_encoding': 'latin1',  # fallback encoding
            'max_content_size': 10 * 1024 * 1024,  # maximum content size
            'max_matches_per_type': 1000,  # maximum matches per type
            'validation_sample_size': 100 * 1024,  # validation sample size
            'min_chunk_size': 512 * 1024,  # minimum chunk size
            'max_chunk_size_memory_ratio': 0.1,  # maximum ratio of chunk size to available memory
            'color_enabled': True,  # whether to enable colored logs
            'progress_enabled': True,  # whether to enable progress display
            'engine': 'auto',  # auto | native | python - see NativeEngine
        }
        
        # user configuration
        self.user_config = {}
        
        # load configuration file
        if config_file and os.path.exists(config_file):
            self._load_config_file(config_file)
        
        # The cleaning rules. These are the byte patterns defined at module
        # level (see "Byte level rule engine" above); they are kept here so that
        # `get_pattern` keeps working, and they are the single source of truth
        # shared by every code path in this script.
        self.byte_patterns = BYTE_RULE_PATTERNS
        
        # SQL keywords - used to identify code blocks
        self.sql_keywords = [
            'SELECT', 'FROM', 'WHERE', 'GROUP BY', 'ORDER BY', 'HAVING',
            'JOIN', 'INNER JOIN', 'LEFT JOIN', 'RIGHT JOIN', 'OUTER JOIN',
            'INSERT INTO', 'UPDATE', 'DELETE FROM', 'CREATE TABLE', 'ALTER TABLE',
            'DROP TABLE', 'TRUNCATE TABLE', 'BEGIN TRANSACTION', 'COMMIT', 'ROLLBACK'
        ]
        
        # semantic markers - used to enhance document structure
        self.semantic_markers = {
            'code_block': {
                'pattern': re.compile(r'```.*?```', re.DOTALL),
                'tag': 'CODE'
            },
            'sql_block': {
                'pattern': re.compile(r'(?i)(' + '|'.join(self.sql_keywords) + r')\s+\w+'),
                'tag': 'SQL'
            },
            'table': {
                'pattern': re.compile(r'^\s*\|.*\|\s*$(?:\s*\|[-:]+\|[-:]+\|\s*$)?', re.MULTILINE),
                'tag': 'TABLE'
            },
            'list': {
                'pattern': re.compile(r'(?:^\s*[-*+]\s+.*$(?:\n\s*[-*+]\s+.*$)+)|(?:^\s*\d+\.\s+.*$(?:\n\s*\d+\.\s+.*$)+)', re.MULTILINE),
                'tag': 'LIST'
            },
            'heading': {
                'pattern': re.compile(r'^\s*#{1,6}\s+.*$', re.MULTILINE),
                'tag': 'HEADING'
            }
        }
    
    def _load_config_file(self, config_file):
        """Load configuration from file
        
        Args:
            config_file: configuration file path
        """
        try:
            import json
            with open(config_file, 'r', encoding='utf-8') as f:
                self.user_config = json.load(f)
        except Exception as e:
            print(f"Warning: Failed to load configuration file: {str(e)}")
    
    def get_config(self, key, default=None):
        """Get configuration value
        
        Args:
            key: configuration key name
            default: default value if key does not exist
            
        Returns:
            configuration value
        """
        # prioritize user configuration, then default configuration, finally the provided default value
        return self.user_config.get(key, self.default_config.get(key, default))
    
    def set_config(self, key, value):
        """Set configuration value
        
        Args:
            key: configuration key name
            value: configuration value
        """
        self.user_config[key] = value
    
    def save_config(self, config_file):
        """Save configuration to file
        
        Args:
            config_file: configuration file path
            
        Returns:
            bool: whether save was successful
        """
        try:
            import json
            with open(config_file, 'w', encoding='utf-8') as f:
                json.dump(self.user_config, f, indent=4)
            return True
        except Exception as e:
            print(f"Warning: Failed to save configuration file: {str(e)}")
            return False
    
    def get_pattern(self, key):
        """Get the compiled byte pattern of one rule
        
        Args:
            key: pattern key name
            
        Returns:
            compiled byte pattern, or None (for `menu_items`, which is decided
            per paragraph in `clean_bytes` rather than by a pattern)
        """
        return self.byte_patterns.get(key)
    
    def get_all_patterns(self):
        """Get all compiled byte patterns
        
        Returns:
            dictionary of all rule patterns
        """
        return self.byte_patterns
    
    def get_semantic_marker(self, key):
        """Get semantic marker
        
        Args:
            key: marker key name
            
        Returns:
            semantic marker
        """
        return self.semantic_markers.get(key)
    
    def get_all_semantic_markers(self):
        """Get all semantic markers
        
        Returns:
            Dictionary of all semantic markers
        """
        return self.semantic_markers
    
    def get_semantic_markers(self):
        """Get semantic marker definitions (compatible interface)
        
        Returns:
            dict: Dictionary of semantic marker definitions
        """
        return self.get_all_semantic_markers()

class LogManager:
    """Log management class, encapsulates log system settings and usage"""
    
    # ANSI color codes
    COLORS = {
        'RESET': '\033[0m',
        'BLACK': '\033[30m',
        'RED': '\033[31m',
        'GREEN': '\033[32m',
        'YELLOW': '\033[33m',
        'BLUE': '\033[34m',
        'MAGENTA': '\033[35m',
        'CYAN': '\033[36m',
        'WHITE': '\033[37m',
        'BOLD': '\033[1m',
        'UNDERLINE': '\033[4m',
    }
    
    def __init__(self, level=logging.INFO):
        """Initialize log manager
        
        Args:
            level: log level
        """
        self.logger = self._setup_logging(level)
        self.progress_start_time = None
        self.progress_last_update = None
        self.progress_total = None
        self.progress_current = None
        self.progress_enabled = True
        self.color_enabled = True
        
        # Check if running in terminal environment
        self.is_terminal = hasattr(sys.stdout, 'isatty') and sys.stdout.isatty()
    
    def _setup_logging(self, level):
        """Configure logging system
        
        Args:
            level: log level
            
        Returns:
            log object
        """
        # Create log format
        log_format = '%(asctime)s [%(levelname)s] %(message)s'
        date_format = '%Y-%m-%d %H:%M:%S'
        
        # Configure logging
        logging.basicConfig(
            level=level,
            format=log_format,
            datefmt=date_format,
            handlers=[
                logging.StreamHandler()  # Output to console
            ]
        )
        
        # Return log object
        return logging.getLogger('c3po')
    
    def _colorize(self, text, color):
        """Add color to text
        
        Args:
            text: text to be colored
            color: color code
            
        Returns:
            str: colored text
        """
        if not self.color_enabled or not self.is_terminal:
            return text
            
        return f"{self.COLORS.get(color, '')}{text}{self.COLORS['RESET']}"
    
    def set_level(self, level):
        """Set log level
        
        Args:
            level: log level
        """
        self.logger.setLevel(level)
    
    def enable_color(self, enabled=True):
        """Enable or disable colored logs
        
        Args:
            enabled: whether to enable
        """
        self.color_enabled = enabled
    
    def debug(self, message):
        """Log debug information
        
        Args:
            message: log message
        """
        self.logger.debug(self._colorize(message, 'CYAN'))
    
    def info(self, message):
        """Log general information
        
        Args:
            message: log message
        """
        self.logger.info(self._colorize(message, 'WHITE'))
    
    def warning(self, message):
        """Log warning information
        
        Args:
            message: log message
        """
        self.logger.warning(self._colorize(message, 'YELLOW'))
    
    def error(self, message):
        """Log error information
        
        Args:
            message: log message
        """
        self.logger.error(self._colorize(message, 'RED'))
    
    def critical(self, message):
        """Log critical error information
        
        Args:
            message: log message
        """
        self.logger.critical(self._colorize(f"{self.COLORS['BOLD']}{message}", 'RED'))
    
    def success(self, message):
        """Log success information
        
        Args:
            message: log message
        """
        self.logger.info(self._colorize(message, 'GREEN'))
    
    def print_progress(self, message, step=None, total_steps=None):
        """Print progress information
        
        Args:
            message: progress message
            step: current step
            total_steps: total steps
        """
        if step is not None and total_steps is not None:
            log_msg = f"[{step}/{total_steps}] {message}"
        else:
            log_msg = message
        
        # Use green for progress information, consistent with success information
        self.logger.info(self._colorize(log_msg, 'GREEN'))
    
    def start_progress(self, total, message="Processing progress"):
        """Start progress tracking
        
        Args:
            total: total count
            message: progress message prefix
        """
        if not self.progress_enabled:
            return
            
        self.progress_start_time = time.time()
        self.progress_last_update = time.time()
        self.progress_total = total
        self.progress_current = 0
        self.progress_message = message
        
        self.info(f"{message}: 0% (0/{total})")
    
    def update_progress(self, current=None, increment=None):
        """Update progress
        
        Args:
            current: current count
            increment: increment
        """
        if not self.progress_enabled or self.progress_total is None:
            return
            
        # Update current progress
        if current is not None:
            self.progress_current = current
        elif increment is not None:
            self.progress_current += increment
        
        # Calculate progress percentage
        percent = self.progress_current / self.progress_total * 100
        
        # Control update frequency to avoid excessive output
        current_time = time.time()
        if current_time - self.progress_last_update < 0.5 and percent < 100:
            return
            
        self.progress_last_update = current_time
        
        # Calculate elapsed time and estimated remaining time
        elapsed = current_time - self.progress_start_time
        if self.progress_current > 0:
            remaining = elapsed * (self.progress_total - self.progress_current) / self.progress_current
            eta = self._format_time(remaining)
            elapsed_str = self._format_time(elapsed)
            
            # Build progress message
            msg = f"{self.progress_message}: {percent:.1f}% ({self.progress_current}/{self.progress_total}) - Time elapsed: {elapsed_str}, Estimated remaining: {eta}"
        else:
            msg = f"{self.progress_message}: {percent:.1f}% ({self.progress_current}/{self.progress_total})"
        
        self.info(msg)
    
    def end_progress(self, message=None):
        """End progress tracking
        
        Args:
            message: end message
        """
        if not self.progress_enabled or self.progress_total is None:
            return
            
        elapsed = time.time() - self.progress_start_time
        elapsed_str = self._format_time(elapsed)
        
        if message:
            self.info(f"{message} - Total time: {elapsed_str}")
        else:
            self.info(f"{self.progress_message} completed - Total time: {elapsed_str}")
        
        # Reset progress status
        self.progress_start_time = None
        self.progress_last_update = None
        self.progress_total = None
        self.progress_current = None
    
    def _format_time(self, seconds):
        """Format time
        
        Args:
            seconds: seconds
            
        Returns:
            str: formatted time string
        """
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            minutes = seconds / 60
            return f"{minutes:.1f}min"
        else:
            hours = seconds / 3600
            minutes = (seconds % 3600) / 60
            return f"{hours:.1f}h {minutes:.0f}min"
    
    def print_separator(self, char='-', length=60):
        """Print separator
        
        Args:
            char: separator character
            length: separator length
        """
        self.info(char * length)
    
    def enable_progress(self, enabled=True):
        """Enable or disable progress display
        
        Args:
            enabled: whether to enable
        """
        self.progress_enabled = enabled

class FileHandler:
    """File handling class, handles file read and write operations"""
    
    def __init__(self, log_manager):
        """Initialize file handler
        
        Args:
            log_manager: log manager instance
        """
        self.log = log_manager
    
    def get_file_info(self, file_path, large_file_threshold):
        """Get file information
        
        Args:
            file_path: file path
            large_file_threshold: large file threshold
        
        Returns:
            dict: dictionary containing file size, modification time and other information, returns None if file does not exist
        """
        if not os.path.exists(file_path):
            self.log.error(f"File not found: {file_path}")
            return None
        
        stats = os.stat(file_path)
        info = {
            'size': stats.st_size,
            'modified': stats.st_mtime,
            'is_large': stats.st_size > large_file_threshold
        }
        
        self.log.debug(f"File info: {file_path}, size: {self.format_size(info['size'])}, last modified: {time.ctime(info['modified'])}")
        return info
    
    def safe_open_file(self, file_path, mode='r', encoding='utf-8'):
        """Safely open file, handle encoding errors
        
        Args:
            file_path: file path
            mode: open mode
            encoding: encoding method
        
        Returns:
            file: file object
        
        Raises:
            IOError: if file cannot be opened or read
        """
        try:
            self.log.debug(f"Attempting to open file with {encoding} encoding: {file_path}")
            return open(file_path, mode=mode, encoding=encoding, errors='replace')
        except UnicodeDecodeError:
            self.log.warning(f"Failed to open file with {encoding} encoding, trying Latin-1 encoding...")
            return open(file_path, mode=mode, encoding='latin1', errors='replace')
        except Exception as e:
            self.log.error(f"Failed to open file: {file_path}, error: {str(e)}")
            raise
    
    def read_range(self, file_path, start, end):
        """Read a byte range of a file

        Args:
            file_path: path of the file
            start: first byte offset (inclusive)
            end: last byte offset (exclusive)

        Returns:
            bytes: the requested range
        """
        with open(file_path, 'rb') as f:
            f.seek(start)
            return f.read(end - start)

    def plan_ranges(self, file_path, chunk_size, max_workers):
        """Plan paragraph aligned byte ranges for parallel processing.

        Ranges always start right after a blank line (`\n\n`) so that no
        paragraph is ever split between two workers. This is what makes the
        output independent of the chunk size and of the worker count.

        Args:
            file_path: path of the file to scan
            chunk_size: target range size in bytes
            max_workers: number of parallel workers

        Returns:
            list: (start, end) tuples covering the file exactly once
        """
        ranges = []
        size = self.get_file_size(file_path)
        if size is None or size == 0:
            return [(0, 0)]
        targets = max(1, (max_workers or 1) * 4)
        if size <= chunk_size or targets <= 1:
            return [(0, size)]
        step = size // targets
        # 4 MiB search window around every target offset
        window = 4 * 1024 * 1024
        with open(file_path, 'rb') as f:
            pos = 0
            for index in range(1, targets):
                want = min(step * index, size)
                f.seek(max(0, want - window))
                blob = f.read(min(size - max(0, want - window), 2 * window))
                cut = self._find_paragraph_break(blob, want - max(0, want - window))
                if cut is not None and pos < cut < size:
                    ranges.append((pos, cut))
                    pos = cut
        ranges.append((pos, size))
        return ranges

    @staticmethod
    def _find_paragraph_break(blob, offset):
        """Return the absolute offset just after the next `\n\n` in blob."""
        search_from = offset
        limit = min(len(blob), offset + 4 * 1024 * 1024)
        while search_from + 1 < limit:
            if blob[search_from] == 0x0A and blob[search_from + 1] == 0x0A:
                return search_from + 2
            search_from += 1
        return None

    def get_file_size(self, file_path):
        """Return the size of a file in bytes, or None when unavailable"""
        try:
            return os.path.getsize(file_path)
        except OSError:
            return None

    def create_string_buffer(self):
        """Create string buffer
        
        Returns:
            StringIO: string buffer object
        """
        return io.StringIO()
    
    def format_size(self, size_bytes):
        """Format file size
        
        Args:
            size_bytes: file size (bytes)
        
        Returns:
            str: formatted size string
        """
        if size_bytes < 1024:
            return f"{size_bytes} B"
        elif size_bytes < 1024 * 1024:
            return f"{size_bytes / 1024:.2f} KB"
        elif size_bytes < 1024 * 1024 * 1024:
            return f"{size_bytes / 1024 / 1024:.2f} MB"
        else:
            return f"{size_bytes / 1024 / 1024 / 1024:.2f} GB"
    
    def format_time(self, seconds):
        """Format time
        
        Args:
            seconds: seconds
        
        Returns:
            str: formatted time string
        """
        if seconds < 60:
            return f"{seconds:.2f} s"
        elif seconds < 3600:
            minutes = seconds / 60
            return f"{minutes:.2f} min"
        else:
            hours = seconds / 3600
            return f"{hours:.2f} h "

class TextProcessor:
    """Text processing class, handles text chunks and format markers"""
    
    def __init__(self, config_manager, log_manager):
        """Initialize text processor
        
        Args:
            config_manager: configuration manager instance
            log_manager: log manager instance
        """
        self.config = config_manager
        self.log = log_manager
    
    def process_chunk(self, chunk, rules=None, keep_blank_lines=False, stats=None):
        """Process a single paragraph aligned range, used for parallel processing

        Args:
            chunk: byte range to process (paragraph aligned, see
                FileHandler.plan_ranges)
            rules: set of enabled rule names, or None for all of them
            keep_blank_lines: keep the line break of a removed line
            stats: optional dict, filled with the number of removals per rule

        Returns:
            tuple: (processed bytes, replacement count)
        """
        # No trimming here on purpose: ranges are paragraph aligned by
        # construction, and the previous "trim to complete paragraphs" step
        # silently dropped the partial paragraph at both ends of every middle
        # chunk (measured: 2.2 MB of a 19 MB document disappeared).
        #
        # `empty_lines` is deliberately *not* applied here. It runs once over
        # the merged document, because a run of line breaks can straddle the
        # seam between two ranges.
        content = clean_bytes(chunk, rules, keep_blank_lines, stats)
        replaced_count = sum(stats.values()) if stats else 0

        self.log.debug(f"Chunk processing completed, removed {replaced_count} items")
        return content, replaced_count

    def process_format_markers(self, content, rules=None, keep_blank_lines=False,
                               stats=None):
        """Process format markers
        
        Args:
            content: byte content to process
            rules: set of enabled rule names, or None for all of them
            keep_blank_lines: keep the line break of a removed line
            stats: optional dict, filled with the number of removals per rule
        
        Returns:
            tuple: (processed bytes, replacement count)
        """
        replaced_count = 0
        for name in sorted(_enabled_rules(rules) or BYTE_RULE_PATTERNS):
            self.log.debug(f"    Applying rule {name}...")

        # One pass over the document, paragraph by paragraph. The previous
        # implementation ran one whole file regex per rule and hashed every
        # match into a dictionary that was never read.
        content = clean_bytes(content, rules, keep_blank_lines, stats)
        replaced_count = sum(stats.values()) if stats else 0

        self.log.info(f"    Total removed format markers: {replaced_count}")
        return content, replaced_count
    
    def add_metadata_markers(self, content, max_content_size=10 * 1024 * 1024, max_matches_per_type=1000, debug=False, enable_semantic_markers=False):
        """Add semantic metadata markers to content (compatible interface)
        
        This method is kept as a compatible interface, actual processing is delegated to SemanticProcessor
        
        Args:
            content: text content to process
            max_content_size: maximum content size, content exceeding this size will be processed in chunks
            max_matches_per_type: maximum matches per type
            debug: whether to output debug information
            enable_semantic_markers: whether to enable semantic marking feature (disabled by default)
        
        Returns:
            str: content with metadata markers added
        """
        # If semantic marker feature is disabled, return original content directly
        if not enable_semantic_markers:
            self.log.debug("Semantic marking feature disabled, returning original content")
            return content
        
        # Temporarily disable all processing, return original content directly
        if debug:
            self.log.warning("Warning: All semantic marking processing temporarily disabled, returning original content")
            return content
            
        try:
            # Use new semantic processor
            from semantic_processor import SemanticProcessor
            processor = SemanticProcessor(self.config, self.log)
            
            # Determine whether to use chunked processing based on content size
            if len(content) > max_content_size:
                return processor.process_chunked(content, chunk_size=max_content_size)
            else:
                return processor.process(content)
        except Exception as e:
            self.log.error(f"Semantic processing error: {str(e)}")
            # Return original content on error
            return content
    
    def get_tqdm_instance(self, iterable=None, total=None, desc=None):
        """Get tqdm progress bar instance, if available
        
        Args:
            iterable: iterable object
            total: total count
            desc: description
        
        Returns:
            tqdm or iterable: tqdm instance or original iterable object
        """
        global TQDM_AVAILABLE
        if TQDM_AVAILABLE:
            from tqdm import tqdm
            return tqdm(iterable, total=total, desc=desc)
        else:
            if desc:
                self.log.info(f"{desc}...")
            return iterable

class ContentValidator:
    """Content validation class, verifies content consistency before and after processing"""

    # Fraction of the input the converter may report removing before the length
    # ratio stops being a hard requirement.
    #
    # A document that is mostly menu blocks, banner lines or option blocks
    # legitimately loses most of its bytes, and demanding that the output kept
    # 60% of the input flagged those as corruption. `menu_banner.txt` is the
    # smallest case: 26 bytes in, 11 out, so the ratio is 0.42 and the old
    # threshold failed it while the native engine passed the same bytes.
    #
    # The constant and the 0.05 relaxation mirror `native/src/verify.rs`
    # (`min_length_ratio = if opts.removed_ratio > 0.3 { 0.05 } else { 0.6 }`),
    # so the two engines reach the same verdict on the same input.
    REMOVED_RATIO_RELAXATION = 0.3
    LENGTH_RATIO_STRICT = 0.6
    LENGTH_RATIO_RELAXED = 0.05

    @classmethod
    def count_content_paragraphs(cls, text):
        """Count `\n\n` delimited paragraphs that are not blank.

        Blank paragraphs are what the `empty_lines` rule removes, so counting
        them would make the retention metric contradict the rule it is checking.

        Args:
            text: text to split

        Returns:
            int: number of paragraphs containing at least one non whitespace
            character
        """
        return sum(1 for para in cls.re_paragraph_split(text) if para.strip())

    @staticmethod
    def re_paragraph_split(text):
        """Split on `\n\n`, the same non overlapping decomposition the oracle uses.

        Args:
            text: text to split

        Returns:
            list[str]: paragraphs, including empty ones
        """
        return re.compile(r'\n\n').split(text)

    @staticmethod
    def MIN_LENGTH_RATIO(removed_ratio):
        """Minimum acceptable output/input length ratio.

        Args:
            removed_ratio: fraction of the input the converter removed, 0.0-1.0

        Returns:
            float: 0.05 when the converter claimed to remove more than 30% of
            the document, otherwise 0.6
        """
        if removed_ratio > ContentValidator.REMOVED_RATIO_RELAXATION:
            return ContentValidator.LENGTH_RATIO_RELAXED
        return ContentValidator.LENGTH_RATIO_STRICT
    
    def __init__(self, config_manager, log_manager):
        """Initialize content validator
        
        Args:
            config_manager: configuration manager instance
            log_manager: log manager instance
        """
        self.config = config_manager
        self.log = log_manager
        
        # Precompile regular expressions
        # Paragraph separator, and it has to be the one the converter and the
        # oracle use: a literal `\n\n`. The old `\n\s*\n` let `\s*` swallow a
        # whole run of newlines as a single separator, so a document of nothing
        # but newlines counted as a handful of paragraphs here and as 50,001 in
        # the native engine. On `many_blank.txt` (100,000 newlines) that made the
        # Python verifier report a paragraph ratio of 1.00 and the native engine
        # 0.00, and the two engines reached opposite verdicts on identical bytes.
        self.re_paragraphs = re.compile(r'\n\n')
        self.re_whitespace = re.compile(r'\s+')
        self.re_keywords = re.compile(r'\b([A-Z]{2,})\b')
        self.re_words = re.compile(r'\b\w+\b')
    
    def validate(self, original, processed, removed_hashes=None, file_size=None,
                 is_large_file=False, removed_ratio=0.0):
        """Unified content validation entry point
        
        Args:
            original: original content (can be complete content or sample dictionary)
            processed: processed content
            removed_hashes: hash value dictionary of removed content (optional)
            file_size: original file size (bytes)
            is_large_file: whether it is a large file
            removed_ratio: fraction of the input the converter reported removing,
                0.0 to 1.0. A document that is mostly menu blocks or banner
                lines legitimately loses most of its bytes, so a low length ratio
                is only a failure signal when the converter claims to have
                removed little. The native engine has always had this; the
                Python path did not, which made the two engines disagree about
                pass/fail on identical bytes. See `MIN_LENGTH_RATIO`.
            
        Returns:
            tuple: (validation result boolean, detailed report)
        """
        self.log.info("Starting content validation...")
        
        # Choose appropriate validation method based on file size and content type
        if is_large_file:
            # Large files use sampling validation
            if isinstance(original, dict):
                # Already a sample dictionary
                return self._validate_with_sampling(original, processed, removed_hashes,
                                                    file_size, removed_ratio)
            else:
                # Need to create sample
                samples = self._create_samples(original)
                return self._validate_with_sampling(samples, processed, removed_hashes,
                                                    file_size or len(original),
                                                    removed_ratio)
        else:
            # Small files use simple validation
            if isinstance(original, dict):
                # Use complete content in dictionary
                if 'full' in original:
                    return self._validate_content_sample(original['full'], processed,
                                                         removed_ratio)
                else:
                    # Merge samples
                    combined = ''.join(original.values())
                    return self._validate_content_sample(combined, processed,
                                                         removed_ratio)
            else:
                # Use complete content directly
                return self._validate_content_sample(original, processed, removed_ratio)
    
    def _create_samples(self, content):
        """Create sample from content
        
        Args:
            content: complete content
            
        Returns:
            dict: sample dictionary
        """
        sample_size = self.config.get_config('validation_sample_size', 100 * 1024)
        samples = {}
        
        # Extract beginning, middle and end parts
        if len(content) <= sample_size * 3:
            # Content is small, use complete content
            samples['full'] = content
        else:
            # Content is large, extract samples
            samples['start'] = content[:sample_size]
            middle_start = (len(content) - sample_size) // 2
            samples['middle'] = content[middle_start:middle_start + sample_size]
            samples['end'] = content[-sample_size:]
            
            # Evenly spaced probes, not random ones. The previous version drew
            # three offsets with `random.randint` and no seed, so the integrity
            # score of the same input changed from run to run; PERFORMANCE.md
            # section 3.4 claims the verifier is a function of the input alone,
            # and that claim was false until these were made deterministic.
            # Three probes at a quarter, a half and three quarters cover the
            # document about as well as three draws would, and reproducibly.
            for i, fraction in enumerate((0.25, 0.5, 0.75)):
                start = int((len(content) - sample_size) * fraction)
                samples[f'probe_{i}'] = content[start:start + sample_size]
        
        return samples
    
    # Change original public method to private method
    def _simple_validate_content(self, original, processed, removed_hashes=None):
        """Simplified content validation function (internal use)
        
        Args:
            original: original content
            processed: processed content
            removed_hashes: hash value dictionary of removed content (optional)
        
        Returns:
            tuple: (validation result boolean, detailed report)
        """
        # For large files, only use samples for validation
        if len(original) > 1024 * 1024 or len(processed) > 1024 * 1024:
            self.log.info("Large file detected, using sampling validation method")
            # Take 100KB from the beginning and end of the file for validation
            sample_size = self.config.get_config('validation_sample_size', 100 * 1024)
            orig_start = original[:sample_size]
            orig_end = original[-sample_size:] if len(original) > sample_size else ""
            proc_start = processed[:sample_size]
            proc_end = processed[-sample_size:] if len(processed) > sample_size else ""
            
            # Merge samples
            original_sample = orig_start + orig_end
            processed_sample = proc_start + proc_end
            
            self.log.debug(f"Original content sample size: {len(original_sample)}, processed content sample size: {len(processed_sample)}")
            
            # Use samples for validation
            return self._validate_content_sample(original_sample, processed_sample)
        else:
            self.log.info("File is small, performing complete validation")
            # Small files are validated directly
            return self._validate_content_sample(original, processed)
    
    def _validate_content_sample(self, original, processed, removed_ratio=0.0):
        """Validate content samples (internal use)
        
        Args:
            original: original content sample
            processed: processed content sample
            removed_ratio: fraction of the input the converter removed, used to
                relax the length threshold. See `ContentValidator.MIN_LENGTH_RATIO`.
        
        Returns:
            tuple: (validation result boolean, detailed report)
        """
        results = {}
        
        # 1. Paragraph count validation
        #
        # Counted over paragraphs that carry content. The `empty_lines` rule
        # exists to delete runs of blank lines, so counting blank paragraphs as
        # "retained content" made the metric disagree with the rule: a document
        # that is mostly newlines loses almost all of its paragraphs by design.
        # Measured on mysql-9.2.info the two definitions agree exactly
        # (125,570 in, 125,569 out, ratio 1.0000 either way), so this only
        # changes degenerate inputs, which is the point.
        orig_paragraphs = self.count_content_paragraphs(original)
        proc_paragraphs = self.count_content_paragraphs(processed)
        # An input with nothing in it preserves everything it has. Dividing by
        # `max(1, 0)` reported 0.00 and failed the gate, so an empty or
        # whitespace only file - a trivially correct conversion - always exited 1.
        para_ratio = (proc_paragraphs / orig_paragraphs) if orig_paragraphs else 1.0
        results['paragraph_ratio'] = para_ratio
        self.log.debug(f"Paragraph count: original={orig_paragraphs}, processed={proc_paragraphs}, ratio={para_ratio:.2f}")
        
        # 2. Content length validation
        orig_length = len(self.re_whitespace.sub('', original))
        proc_length = len(self.re_whitespace.sub('', processed))
        length_ratio = (proc_length / orig_length) if orig_length else 1.0
        results['length_ratio'] = length_ratio
        self.log.debug(f"Content length: original={orig_length}, processed={proc_length}, ratio={length_ratio:.2f}")
        
        # 3. Keyword retention validation
        orig_keywords = set(self.re_keywords.findall(original))
        proc_keywords = set(self.re_keywords.findall(processed))
        
        # Calculate keyword retention rate
        if orig_keywords:
            keyword_retention = len(proc_keywords.intersection(orig_keywords)) / len(orig_keywords)
            self.log.debug(f"Keywords: original={len(orig_keywords)}, retained={len(proc_keywords.intersection(orig_keywords))}, retention rate={keyword_retention:.2%}")
        else:
            keyword_retention = 1.0
            self.log.debug("No keywords found, default retention rate is 100%")
        results['keyword_retention'] = keyword_retention
        
        # 4. Content sampling similarity check
        similarity_scores = []
        # Randomly select several content blocks for similarity comparison
        sample_size = min(3, max(1, orig_paragraphs // 50))
        
        if orig_paragraphs > 5:
            # Select sample paragraphs from original text
            paragraphs = self.re_paragraphs.split(original)
            self.log.debug(f"Selected {sample_size} paragraphs for similarity check")
            
            # Use stratified sampling to ensure samples are selected from different parts of the document
            if len(paragraphs) > sample_size * 3:
                # Stratified sampling
                section_size = len(paragraphs) // sample_size
                samples = [paragraphs[i * section_size] for i in range(sample_size)]
                self.log.debug(f"Using stratified sampling, selecting one paragraph every {section_size} paragraphs")
            else:
                # Evenly spaced, not random. `random.sample` here made the
                # integrity score depend on the interpreter's RNG state, so the
                # same file could report a different score on every run.
                step = max(1, len(paragraphs) // max(1, sample_size))
                samples = [paragraphs[i * step % len(paragraphs)]
                           for i in range(min(sample_size, len(paragraphs)))]
                self.log.debug(
                    f"Using evenly spaced sampling, one paragraph every {step}")
            
            # Calculate similarity
            for i, sample in enumerate(samples):
                if len(sample) < 20:  # Ignore samples that are too short
                    self.log.debug(f"Sample {i + 1} is too short, skipping")
                    continue
                
                # Calculate best similarity
                best_score = self.calculate_best_similarity(sample, processed)
                self.log.debug(f"Sample {i + 1} best similarity: {best_score:.2%}")
                if best_score > 0:
                    similarity_scores.append(best_score)
        
        # Calculate average sampling similarity
        avg_similarity = sum(similarity_scores) / max(1, len(similarity_scores)) if similarity_scores else 0
        results['sampled_similarity'] = avg_similarity
        self.log.debug(f"Average sampling similarity: {avg_similarity:.2%}")
        
        # Comprehensive scoring and analysis
        # Set weights and thresholds for each dimension
        weights = {
            'paragraph_ratio': 0.3,  # threshold: 0.5-1.5
            'length_ratio': 0.4,  # threshold: 0.7-1.2
            'keyword_retention': 0.2,  # threshold: 0.25 (lower requirement)
            'sampled_similarity': 0.1,  # threshold: 0.1 (lower requirement)
        }
        
        # Calculate weighted score
        score = 0
        for metric, value in results.items():
            # For ratio-type metrics, if it exceeds 1.5, use 1.5 to calculate the score
            if metric in ['paragraph_ratio', 'length_ratio'] and value > 1.5:
                score += weights.get(metric, 0) * 1.5
            else:
                score += weights.get(metric, 0) * value
        
        self.log.debug(f"Content integrity weighted score: {min(score, 1.0) * 100:.2f}%")
        
        # Generate detailed report
        report = [
            f"Content integrity score: {min(score, 1.0) * 100:.2f}%",
            f"- Paragraph retention ratio: {min(results['paragraph_ratio'], 1.5):.2f} (ideal: 0.5-1.5)",
            f"- Content length ratio: {min(results['length_ratio'], 1.5):.2f} (ideal: 0.7-1.2)",
            f"- Keyword retention rate: {results['keyword_retention']:.2%} (ideal: >25%)",
            f"- Content sampling similarity: {results['sampled_similarity']:.2%} (ideal: >10%)"
        ]
        
        # Final determination - using more relaxed standards, suitable for simplified conversion
        if (results['length_ratio'] < self.MIN_LENGTH_RATIO(removed_ratio) or
                results['keyword_retention'] < 0.25):  # significantly reduced keyword retention requirement
            self.log.warning("Content validation failed")
            return False, '\n'.join(report)
        else:
            self.log.info("Content validation passed")
            return True, '\n'.join(report)
    
    def calculate_best_similarity(self, sample, processed_text):
        """Calculate the best similarity between sample and processed text
        
        Args:
            sample: Sample text
            processed_text: Complete processed text
        
        Returns:
            float: Best similarity score
        """
        # For large texts, only use the first and last 100KB for similarity calculation
        if len(processed_text) > 200 * 1024:
            self.log.debug("Processed text is large, only using the first and last 100KB for similarity calculation")
            sample_size = 100 * 1024
            proc_start = processed_text[:sample_size]
            proc_end = processed_text[-sample_size:]
            processed_text = proc_start + proc_end
        
        proc_paragraphs = self.re_paragraphs.split(processed_text)
        best_score = 0
        
        # For large documents, compare against an evenly spaced subset. This was
        # `random.sample(proc_paragraphs, 50)`, unseeded, which is the single
        # largest source of run to run variation in the reported score: on a
        # 400 paragraph document the score moved between 98.33% and 99.44% over
        # six identical runs. A fixed stride over the whole document is both
        # reproducible and a better spread than 50 random draws.
        if len(proc_paragraphs) > 50:
            stride = len(proc_paragraphs) / 50.0
            compare_set = [proc_paragraphs[int(i * stride)] for i in range(50)]
            self.log.debug(
                f"Processed text has {len(proc_paragraphs)} paragraphs > 50, "
                f"comparing against 50 evenly spaced paragraphs (stride "
                f"{stride:.2f})")
        else:
            self.log.debug(f"Processed text has {len(proc_paragraphs)} paragraphs <= 50, using all paragraphs for comparison")
            compare_set = proc_paragraphs
        
        for pp in compare_set:
            # Use more efficient similarity calculation
            s1 = set(sample.lower().split())
            s2 = set(pp.lower().split())
            if not s1 or not s2:
                continue
            
            # Use Jaccard similarity, faster calculation
            intersection = len(s1.intersection(s2))
            union = len(s1.union(s2))
            score = intersection / max(1, union)
            
            best_score = max(best_score, score)
        
        return best_score
    
    def _validate_with_sampling(self, original_samples, processed, removed_hashes=None,
                                file_size=None, removed_ratio=0.0):
        """Validate large file content using sampling and statistical methods (internal use)
        
        Args:
            original_samples: sample dictionary of original content, keys are position identifiers
            processed: complete processed content
            removed_hashes: hash value dictionary of removed content (optional)
            file_size: original file size (bytes)
            removed_ratio: fraction of the input the converter removed, used to
                relax the length threshold. See `ContentValidator.MIN_LENGTH_RATIO`.
            
        Returns:
            tuple: (validation result boolean, detailed report)
        """
        self.log.info("Starting sampling statistical verification...")
        
        # Initialize results collector
        metrics = {
            'paragraph_ratios': [],
            'length_ratios': [],
            'keyword_retentions': [],
            'similarity_scores': [],
            'entropy_changes': [],
            'statistical_significance': []
        }
        
        # Basic statistical information of processed content
        # Content paragraphs only, for the same reason as in
        # `_validate_content_sample`: blank paragraphs are what `empty_lines`
        # deletes, so counting them would make the ratio contradict the rule.
        proc_paragraphs = self.count_content_paragraphs(processed)
        proc_length = len(self.re_whitespace.sub('', processed))
        proc_keywords = set(self.re_keywords.findall(processed))
        
        # Calculate entropy of processed text
        proc_entropy = self._calculate_entropy(processed)
        
        # Validate each sample
        for position, sample in original_samples.items():
            self.log.debug(f"Validating sample: {position}")
            
            # 1. Paragraph count ratio
            orig_paragraphs = self.count_content_paragraphs(sample)
            para_ratio = proc_paragraphs / max(1, orig_paragraphs * (file_size / max(1, len(sample))))
            metrics['paragraph_ratios'].append(min(para_ratio, 1.5))
            
            # 2. Content length ratio
            orig_length = len(self.re_whitespace.sub('', sample))
            length_ratio = proc_length / max(1, orig_length * (file_size / max(1, len(sample))))
            metrics['length_ratios'].append(min(length_ratio, 1.5))
            
            # 3. Keyword retention rate
            orig_keywords_sample = set(self.re_keywords.findall(sample))
            if orig_keywords_sample:
                keyword_retention = len(proc_keywords.intersection(orig_keywords_sample)) / len(orig_keywords_sample)
                metrics['keyword_retentions'].append(keyword_retention)
            
            # 4. Content similarity
            best_score = self.calculate_best_similarity(sample, processed)
            metrics['similarity_scores'].append(best_score)
            
            # 5. Entropy change - measuring information content change
            orig_entropy = self._calculate_entropy(sample)
            entropy_change = proc_entropy / max(0.001, orig_entropy)  # prevent division by zero
            metrics['entropy_changes'].append(min(entropy_change, 1.5))
            
            # 6. Statistical significance - comparing word frequency distributions
            significance = self._calculate_statistical_significance(sample, processed)
            metrics['statistical_significance'].append(significance)
        
        # Calculate average values for each metric
        avg_metrics = {k: sum(v) / max(1, len(v)) for k, v in metrics.items() if v}
        
        # Set weights
        weights = {
            'paragraph_ratios': 0.15,
            'length_ratios': 0.25,
            'keyword_retentions': 0.20,
            'similarity_scores': 0.15,
            'entropy_changes': 0.15,
            'statistical_significance': 0.10
        }
        
        # Calculate weighted score
        score = 0
        for metric, value in avg_metrics.items():
            score += weights.get(metric, 0) * value
        
        # Generate detailed report
        report = [
            f"Content integrity score: {min(score, 1.0) * 100:.2f}%",
            f"- Paragraph retention ratio: {avg_metrics.get('paragraph_ratios', 0):.2f} (ideal: 0.5-1.5)",
            f"- Content length ratio: {avg_metrics.get('length_ratios', 0):.2f} (ideal: 0.7-1.2)",
            f"- Keyword retention rate: {avg_metrics.get('keyword_retentions', 0):.2%} (ideal: >25%)",
            f"- Content sampling similarity: {avg_metrics.get('similarity_scores', 0):.2%} (ideal: >10%)",
            f"- Information entropy ratio: {avg_metrics.get('entropy_changes', 0):.2f} (ideal: 0.8-1.2)",
            f"- Statistical significance: {avg_metrics.get('statistical_significance', 0):.2f} (ideal: >0.6)"
        ]
        
        # Final determination - using more comprehensive evaluation criteria
        if (avg_metrics.get('length_ratios', 0) < self.MIN_LENGTH_RATIO(removed_ratio) or
                avg_metrics.get('keyword_retentions', 0) < 0.25 or
                avg_metrics.get('statistical_significance', 0) < 0.5):
            self.log.warning("Content validation failed")
            return False, '\n'.join(report)
        else:
            self.log.info("Content validation passed")
            return True, '\n'.join(report)
    
    def _calculate_entropy(self, text):
        """Calculate the information entropy of a text
        
        Args:
            text: text to calculate entropy for
            
        Returns:
            float: information entropy value
        """
        # Remove whitespace characters to focus on actual content
        text = self.re_whitespace.sub('', text)
        if not text:
            return 0
            
        # Calculate character frequency
        freq = {}
        for char in text:
            freq[char] = freq.get(char, 0) + 1
            
        # Calculate entropy
        length = len(text)
        entropy = 0
        for count in freq.values():
            probability = count / length
            entropy -= probability * (math.log(probability) / math.log(2))
            
        return entropy
    
    def _calculate_statistical_significance(self, sample, full_text):
        """Calculate the statistical significance of a sample compared to the full text
        
        Args:
            sample: sample text
            full_text: full text
            
        Returns:
            float: statistical significance score (0-1)
        """
        # Simplify to word frequency distribution comparison
        # Extract words (simple tokenization)
        sample_words = self.re_words.findall(sample.lower())
        full_words = self.re_words.findall(full_text.lower())
        
        if not sample_words or not full_words:
            return 1.0  # If no words, default to perfect match
            
        # Calculate word frequency in sample
        sample_freq = {}
        for word in sample_words:
            if len(word) > 1:  # Ignore single-character words
                sample_freq[word] = sample_freq.get(word, 0) + 1
                
        # Calculate word frequency in full text
        full_freq = {}
        for word in full_words:
            if len(word) > 1:  # Ignore single-character words
                full_freq[word] = full_freq.get(word, 0) + 1
                
        # Calculate frequency vector cosine similarity
        common_words = set(sample_freq.keys()).intersection(set(full_freq.keys()))
        if not common_words:
            return 0.0
            
        # Calculate dot product of frequency vectors
        dot_product = sum(sample_freq[word] * full_freq[word] for word in common_words)
        sample_magnitude = math.sqrt(sum(freq**2 for freq in sample_freq.values()))
        full_magnitude = math.sqrt(sum(freq**2 for freq in full_freq.values()))
        
        if sample_magnitude == 0 or full_magnitude == 0:
            return 0.0
            
        return dot_product / (sample_magnitude * full_magnitude)

class Converter:
    """Converter class, coordinates the work of various components to implement a complete conversion process"""
    
    def __init__(self, config_manager, log_manager, file_handler, text_processor, content_validator, error_handler):
        """Initialize the converter
        
        Args:
            config_manager: configuration manager instance
            log_manager: log manager instance
            file_handler: file handler instance
            text_processor: text processor instance
            content_validator: content validator instance
            error_handler: error handler instance
        """
        self.config = config_manager
        self.log = log_manager
        self.file = file_handler
        self.processor = text_processor
        self.validator = content_validator
        self.error_handler = error_handler
        
        # Initialize semantic processor (delayed import to avoid circular dependency)
        self.semantic_processor = None
    
    def convert(self, input_file, output_file, verify=True, chunk_size=1024 * 1024, max_workers=None, debug=False, enable_semantic_markers=False, rules=None, keep_blank_lines=False, stats_out=None):
        """Convert info file to plain text, supports large file processing, maintains simple conversion
        
        Args:
            input_file: input file path
            output_file: output file path
            verify: whether to verify content
            chunk_size: chunk size
            max_workers: maximum number of worker threads
            debug: whether to output debug information
            enable_semantic_markers: whether to enable semantic marking feature (disabled by default)
            rules: set of enabled rule names, or None for all of them
            keep_blank_lines: keep the line break of a removed banner/separator
                line, the `--blank-lines=keep` behaviour
            stats_out: optional dict, filled with the per rule removal counts
                and the input/output byte counts
        
        Returns:
            tuple: (success flag, message)
        """
        try:
            # Check if input file exists
            if not os.path.exists(input_file):
                return self.error_handler.handle_error(Exception(f"File not found: {input_file}"), "File check", fatal=True)
            
            # Get total file size for progress display
            file_info = self.file.get_file_info(input_file, self.config.get_config('large_file_threshold'))
            if file_info is None:
                return self.error_handler.handle_error(Exception(f"Unable to get file information for {input_file}"), "File information retrieval", fatal=True)
            
            file_size = file_info['size']
            
            # Dynamically adjust chunk_size
            if file_size > self.config.get_config('large_file_threshold'):
                # Adjust chunk_size based on file size
                if file_size > 1024 * 1024 * 1024:  # larger than 1GB
                    chunk_size = 4 * 1024 * 1024  # 4MB
                elif file_size > 100 * 1024 * 1024:  # larger than 100MB
                    chunk_size = 2 * 1024 * 1024  # 2MB
                
                # Adjust chunk_size based on available memory
                try:
                    import psutil
                    available_memory = psutil.virtual_memory().available
                    # Ensure chunk_size does not exceed 10% of available memory
                    max_chunk_size = available_memory // 10
                    if chunk_size > max_chunk_size:
                        chunk_size = max(max_chunk_size, 512 * 1024)  # minimum not less than 512KB
                        self.log.info(f"Adjusted chunk_size to {chunk_size / 1024 / 1024:.2f} MB based on available memory")
                except ImportError:
                    self.log.debug("psutil library is not available, unable to adjust chunk_size based on available memory")
                
                # Dynamically adjust the number of worker threads
                if max_workers is None:
                    import multiprocessing
                    max_workers = max(1, multiprocessing.cpu_count() - 1)  # reserve one core for the system
                
                self.log.info(f"[Notice] File is large ({file_size / 1024 / 1024:.2f} MB), using chunked parallel processing")
                self.log.info(f"Chunk size: {chunk_size / 1024 / 1024:.2f} MB, number of worker threads: {max_workers}")
                use_chunking = True
            else:
                use_chunking = False

            # `empty_lines` is the one rule that runs over the merged document
            # instead of per range, because a run of line breaks can straddle a
            # seam between two ranges.
            skip_empty_line_normalization = rules is not None and 'empty_lines' not in rules
            
            # Per rule removal counts, filled in below and reported by --stats
            merged_stats = {}
            
            self.log.print_progress(f"Reading file: {input_file}", 1, 6)
            
            # Streamed reading and processing to reduce memory usage
            if use_chunking:
                # Paragraph aligned ranges. Every worker owns whole paragraphs,
                # so the pieces can simply be concatenated: nothing is dropped
                # at the seams and the output no longer depends on chunk_size,
                # worker count or scheduling order.
                original_content_samples = {}
                total_replaced_count = 0

                ranges = self.file.plan_ranges(input_file, chunk_size, max_workers)
                self.log.info(
                    f"File divided into {len(ranges)} paragraph aligned ranges "
                    f"(target {chunk_size / 1024 / 1024:.2f} MB)"
                )

                # Deterministic verification samples (the previous implementation
                # used unseeded random sampling, so scores varied run to run)
                sample_size = self.config.get_config('validation_sample_size')
                with open(input_file, 'rb') as probe:
                    original_content_samples['start'] = _decode(probe.read(sample_size))
                    if file_size > sample_size * 3:
                        probe.seek((file_size - sample_size) // 2)
                        original_content_samples['middle'] = _decode(probe.read(sample_size))
                        probe.seek(file_size - sample_size)
                        original_content_samples['end'] = _decode(probe.read(sample_size))

                def process_range(bounds):
                    start, end = bounds
                    raw = self.file.read_range(input_file, start, end)
                    # Raw bytes in, raw bytes out. Decoding here would rewrite
                    # invalid UTF-8 into U+FFFD and diverge from the native
                    # engine, which passes those bytes through untouched.
                    local_stats = {}
                    cleaned = self.processor.process_chunk(
                        raw, rules, keep_blank_lines, local_stats)
                    return cleaned[0], sum(local_stats.values()), local_stats

                # Create thread pool
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = [executor.submit(process_range, bounds) for bounds in ranges]
                    future_to_index = {f: i for i, f in enumerate(futures)}
                    results = [None] * len(futures)

                    self.log.print_progress("Starting format marker processing", 2, 6)
                    self.log.start_progress(len(futures), "Processing file ranges")
                    completed = 0
                    for future in concurrent.futures.as_completed(futures):
                        index = future_to_index[future]
                        try:
                            results[index] = future.result()
                        except Exception as e:
                            return self.error_handler.handle_error(e, "Range processing", fatal=True)
                        completed += 1
                        self.log.update_progress(completed)
                    self.log.end_progress()

                # Merge results, order is guaranteed by the index mapping
                self.log.start_progress(len(results), "Merging processing results")
                processed_chunks = []
                for i, result in enumerate(results):
                    processed_chunk, replaced_count, local_stats = result
                    processed_chunks.append(processed_chunk)
                    total_replaced_count += replaced_count
                    for key, count in local_stats.items():
                        merged_stats[key] = merged_stats.get(key, 0) + count
                    self.log.update_progress(i + 1)
                self.log.end_progress()

                content = b''.join(processed_chunks)
                self.log.info(f"    Total removed {total_replaced_count} items")
            
            else:
                # Small files are processed directly. Read as bytes: the rules
                # work on bytes, and decoding here would rewrite invalid UTF-8
                # into U+FFFD instead of passing it through.
                try:
                    with open(input_file, 'rb') as f:
                        original_content = f.read()
                except IOError as e:
                    return self.error_handler.handle_error(e, "File reading", fatal=True)
                
                # Create a copy of the content for processing
                content = original_content
                original_content_samples = {'full': original_content}  # small files save complete content
                
                self.log.print_progress("Starting format marker processing", 2, 6)
                
                if rules is not None and 'empty_lines' not in rules:
                    skip_empty_line_normalization = True
                
                try:
                    # Process format markers
                    content, replaced_count = self.processor.process_format_markers(
                        content, rules, keep_blank_lines, merged_stats
                    )
                except Exception as e:
                    return self.error_handler.handle_error(e, "Format marker processing", fatal=True)
                
                self.log.info(f"    Total removed {replaced_count} format items")
            
            # Normalize empty lines - a simple formatting that does not significantly modify the content.
            # Once over the whole document, so a run of line breaks that straddles
            # two range seams is still collapsed.
            self.log.print_progress("Normalizing document format", 3, 6)
            try:
                if not skip_empty_line_normalization:
                    content = collapse_blank_lines(content, merged_stats)
            except Exception as e:
                return self.error_handler.handle_error(e, "Empty line normalization", fatal=True)
            
            # Apply semantic processing (if enabled)
            if enable_semantic_markers:
                self.log.print_progress("Applying semantic markers", 4, 6)
                try:
                    # Delayed import of semantic processor to avoid circular dependency
                    if self.semantic_processor is None:
                        from semantic_processor import SemanticProcessor
                        self.semantic_processor = SemanticProcessor(self.config, self.log, self.error_handler)
                    
                    # The marker pass is text based, so it is the one place that
                    # decodes. `surrogateescape` rather than `replace`, because
                    # it round trips: every byte that is not valid UTF-8 comes
                    # back out unchanged instead of turning into U+FFFD.
                    text = content.decode('utf-8', errors='surrogateescape')
                    # Determine whether to use chunked processing based on content size
                    max_content_size = self.config.get_config('max_content_size')
                    if len(text) > max_content_size:
                        text = self.semantic_processor.process_chunked(text, chunk_size=max_content_size)
                    else:
                        text = self.semantic_processor.process(text)
                    content = text.encode('utf-8', errors='surrogateescape')
                except Exception as e:
                    self.log.warning(f"Semantic processing error: {str(e)}, using original content")
                    # Semantic processing failure should not interrupt the entire conversion process
            
            self.log.print_progress(f"Saving to: {output_file}", 5, 6)
            # Save processed bytes. Written in binary mode: the conversion must
            # not re-encode anything, or invalid UTF-8 in the input would come
            # out as U+FFFD while the native engine passes it through.
            try:
                with open(output_file, 'wb') as f:
                    f.write(content)
            except IOError as e:
                return self.error_handler.handle_error(e, "File saving", fatal=True)
            
            # Content verification
            validation_result = None
            if verify:
                self.log.print_progress("Performing content integrity verification", 6, 6)
                
                try:
                    # Verification is a heuristic over text, so this is the only
                    # other place that decodes. The output file has already been
                    # written, so a decoding choice here cannot change it.
                    processed_text = content.decode('utf-8', errors='replace')
                    # How much of the document the rules were supposed to remove.
                    # The native engine feeds this to its verifier
                    # (`native/src/main.rs` computes `stats.removed_bytes() /
                    # stats.input_bytes`), and without it the Python verifier held
                    # the output to 60% of the input no matter how much the rules
                    # legitimately deleted. Measured on 20 edge case documents:
                    # `menu_banner.txt` (26 -> 11 bytes), `nul_bytes.txt`,
                    # `only_dashes.txt` and `tab_indent.txt` all produced identical
                    # bytes under both engines but Python exited 1 while native
                    # exited 0. See `ContentValidator.MIN_LENGTH_RATIO`.
                    removed_ratio = (
                        (file_size - len(content)) / file_size if file_size else 0.0
                    )
                    # Improved verification method using multiple statistical indicators
                    if use_chunking:
                        # Large files use sampling verification. `is_large_file`
                        # has to be passed: without it `validate` falls into the
                        # small file branch, concatenates the three 100 KB samples
                        # into 300 KB and compares that against the *whole*
                        # output. On mysql-9.2.info that is 307,200 sample chars
                        # against 19,707,113 output chars, a ratio of 64.15 which
                        # the report then clamps to 1.50 - so the length check
                        # could never fail and the score was a meaningless 100%.
                        # The sampling branch scales each sample by
                        # file_size / len(sample) and reports 0.85, which is a
                        # real measurement.
                        validation_result = self.validator.validate(
                            original_content_samples,
                            processed_text,
                            None,
                            file_size,
                            is_large_file=True,
                            removed_ratio=removed_ratio,
                        )
                    else:
                        # Small files use complete verification
                        validation_result = self.validator.validate(
                            original_content_samples['full'].decode('utf-8', errors='replace'),
                            processed_text,
                            None,
                            file_size,
                            removed_ratio=removed_ratio,
                        )
                    
                    if not validation_result[0]:
                        self.log.warning(f"Warning: Content verification failed - {validation_result[1]}")
                        return False, f"Warning: Content verification failed - {validation_result[1]}"
                except Exception as e:
                    return self.error_handler.handle_error(e, "Content verification", fatal=False, return_value=(False, "Content verification failed, but file processing is complete"))
            else:
                self.log.print_progress("Skipping content verification", 6, 6)
            
            # Report the per rule counts when the caller asked for them. The
            # native engine has had --stats for a while but the Python path
            # silently ignored it; both engines now report the same keys.
            if stats_out is not None:
                stats_out['input_bytes'] = file_size
                stats_out['output_bytes'] = len(content)
                stats_out['rules_detail'] = {
                    name: merged_stats.get(name, 0) for name in RULE_NAMES
                }
            
            return True, f"Conversion successful!\n  - Content integrity score: {validation_result[1].split('Content integrity score: ')[1].replace('- ', '  - ') if validation_result else ''}"
            
        except Exception as e:
            return self.error_handler.handle_error(e, "Conversion process", fatal=True)

class NativeEngine:
    """Bridge to the compiled Rust engine in `native/`.

    The Rust engine is a drop in replacement that produces byte identical output
    and roughly two orders of magnitude faster (PERFORMANCE.md section 1 and
    section 4). When the binary is not available everything keeps working
    through the pure Python path, so the tool never gains a hard dependency on
    a Rust toolchain.

    Engine selection, measured:

    ==================  =========================  ==================
    `C3PO_NATIVE`       `--engine`                 result
    ==================  =========================  ==================
    unset or valid      `auto`                     native
    unset or valid      `native`                   native
    unset or valid      `python`                   python
    not executable      `auto`                     warning, then python
    not executable      `native`                   exit 2
    not executable      `python`                   python
    ==================  =========================  ==================

    Any other `--engine` value is rejected at parse time with exit 2; it used
    to fall through to the `auto` branch and silently run the native engine.
    """

    #: paths searched for the compiled binary, in order
    CANDIDATES = (
        "native/target/release/c3po-native",
        "native/target/debug/c3po-native",
    )

    def __init__(self, log):
        self.log = log
        self.root = os.path.dirname(os.path.abspath(__file__))

    def find(self):
        """Return the path of a usable native binary, or None

        `C3PO_NATIVE` is authoritative: when it is set, only that path is
        considered. That makes the behaviour predictable in tests and lets a
        deployment pin a specific build.
        """
        pinned = os.environ.get("C3PO_NATIVE")
        if pinned is not None:
            if os.path.isfile(pinned) and os.access(pinned, os.X_OK):
                return pinned
            self.log.warning(f"C3PO_NATIVE={pinned} is not an executable file")
            return None

        for candidate in self.CANDIDATES:
            path = os.path.join(self.root, candidate)
            if os.path.isfile(path) and os.access(path, os.X_OK):
                return path

        return shutil.which("c3po-native")

    @staticmethod
    def build_command(binary, input_file, output_file, options):
        """Translate the Python CLI into native engine arguments"""
        cmd = [binary, input_file, output_file]
        if not options['verify']:
            cmd.append("--no-verify")
        if options.get('rules'):
            cmd.append(f"--rules={options['rules']}")
        if options.get('blank_lines'):
            cmd.append(f"--blank-lines={options['blank_lines']}")
        if options.get('stats'):
            cmd.append("--stats")
        if options.get('stats_json'):
            cmd.append(f"--stats-json={options['stats_json']}")
        workers = options.get('max_workers')
        if workers:
            cmd.append(f"--workers={workers}")
        cmd.append("--log=" + ("info" if options.get('debug') else "error"))
        # Keep the Python UX: no extra chatter unless statistics were asked for.
        if not (options.get('stats') or options.get('stats_json') or options.get('debug')):
            cmd.append("--quiet")
        return cmd

    def run(self, input_file, output_file, options):
        """Run the native engine, returns (success, message, returncode)"""
        binary = self.find()
        if not binary:
            return False, "native engine not found", 127
        cmd = self.build_command(binary, input_file, output_file, options)
        self.log.info(f"Native engine: {binary}")
        self.log.debug(" ".join(cmd))
        try:
            proc = subprocess.run(cmd)
        except OSError as e:
            return False, f"cannot execute {binary}: {e}", 1
        if proc.returncode == 0:
            return True, "Conversion successful (native engine)", 0
        return False, f"native engine exited with code {proc.returncode}", proc.returncode


class Application:
    """Application class, handles command-line arguments, initializes and runs the converter"""
    
    def __init__(self):
        """Initialize application"""
        self.config = ConfigManager()
        self.log = LogManager()
        self.file = FileHandler(self.log)
        self.processor = TextProcessor(self.config, self.log)
        self.validator = ContentValidator(self.config, self.log)
        self.error_handler = ErrorHandler(self.log)
        self.converter = Converter(self.config, self.log, self.file, self.processor, self.validator, self.error_handler)
    
    def parse_args(self):
        """Parse command-line arguments
        
        Returns:
            dict: parsed argument dictionary
        """
        if len(sys.argv) < 3:
            print(__doc__)
            sys.exit(1)
        
        input_file = sys.argv[1]
        output_file = sys.argv[2]
        
        # Parse optional arguments
        verify = self.config.get_config('verify')
        max_workers = self.config.get_config('max_workers')
        debug = self.config.get_config('debug')
        log_level = self.config.get_config('log_level')
        enable_semantic_markers = self.config.get_config('enable_semantic_markers')
        engine = self.config.get_config('engine')
        rules = None
        blank_lines = None
        stats = False
        stats_json = None
        
        for arg in sys.argv[3:]:
            if arg.startswith('--workers='):
                try:
                    max_workers = int(arg.split('=')[1])
                    if max_workers <= 0:
                        self.log.warning("Number of worker threads must be greater than 0, using default value")
                        max_workers = self.config.get_config('max_workers')
                except ValueError:
                    self.log.warning("Warning: Invalid worker count, using default value")
            elif arg == '--debug':
                debug = True
                log_level = logging.DEBUG
            elif arg == '--no-verify':
                verify = False
            elif arg == '--enable-semantic-markers':
                enable_semantic_markers = True
            elif arg.startswith('--engine='):
                engine = arg.split('=', 1)[1]
                # Validated like `--rules` and `--blank-lines` are. Without this
                # `--engine=bogus`, `--engine=AUTO` and `--engine=` all fell
                # through to the `else` branch and silently ran the native
                # engine, so a typo asked for the pure Python path and got the
                # one the caller was trying to avoid. Measured: `auto`,
                # `native`, `python`, `bogus`, `AUTO`, `Native` and the empty
                # string all reported "Engine: native".
                if engine not in ('auto', 'native', 'python'):
                    self.log.error(
                        "error: --engine must be 'auto', 'native' or 'python', "
                        f"got '{engine}'")
                    return None
            elif arg.startswith('--rules='):
                rules = arg.split('=', 1)[1]
                try:
                    parse_rule_spec(rules)
                except ValueError as exc:
                    self.log.error(str(exc))
                    self.log.error(f"Valid rules: {', '.join(sorted(RULE_NAMES))}")
                    return None
            elif arg.startswith('--blank-lines='):
                blank_lines = arg.split('=', 1)[1]
                # Validated here as well as in the Rust engine, so both engines
                # reject the same bad value with the same wording instead of one
                # of them silently ignoring it.
                if blank_lines not in ('drop', 'keep', 'keep-blank'):
                    # The message used to name only two values while the check
                    # accepted three, so `--blank-lines=keep-blank` worked and
                    # `--blank-lines=bogus` told the caller about a value that
                    # would have been accepted.
                    self.log.error(
                        "error: --blank-lines must be 'drop', 'keep' or "
                        f"'keep-blank', got '{blank_lines}'")
                    return None
            elif arg == '--stats':
                stats = True
            elif arg.startswith('--stats-json='):
                stats_json = arg.split('=', 1)[1]
            elif arg.startswith('--log='):
                level_name = arg.split('=')[1].upper()
                if hasattr(logging, level_name):
                    log_level = getattr(logging, level_name)
                else:
                    self.log.warning(f"Warning: Invalid log level '{level_name}', using default value")
        
        return {
            'input_file': input_file,
            'output_file': output_file,
            'verify': verify,
            'max_workers': max_workers,
            'debug': debug,
            'log_level': log_level,
            'enable_semantic_markers': enable_semantic_markers,
            'engine': engine,
            'rules': rules,
            'blank_lines': blank_lines,
            'stats': stats,
            'stats_json': stats_json,
        }
    
    def run(self):
        """Run application"""
        # Parse arguments
        args = self.parse_args()
        if args is None:
            sys.exit(2)
        
        # Set log level
        self.log.set_level(args['log_level'])
        
        # Display processing information
        self.log.print_separator()
        self.log.info(f"C3PO - INFO File Conversion Tool v{__version__}")
        self.log.info(f"Input file: {args['input_file']}")
        self.log.info(f"Output file: {args['output_file']}")
        self.log.info(f"Number of worker threads: {args['max_workers'] if args['max_workers'] else 'automatic'}")
        self.log.info(f"Debug mode: {'enabled' if args['debug'] else 'disabled'}")
        self.log.info(f"Content verification: {'enabled' if args['verify'] else 'disabled'}")
        self.log.info(f"Semantic marking: {'enabled' if args['enable_semantic_markers'] else 'disabled'}")
        self.log.info(f"Log level: {logging.getLevelName(args['log_level'])}")

        # Pick an engine. `auto` prefers the compiled Rust engine and falls
        # back to pure Python when it is not built yet.
        engine = args['engine']
        native = NativeEngine(self.log)
        binary = native.find()
        use_native = False
        if engine == 'native':
            if binary:
                use_native = True
            else:
                self.log.error("--engine=native requested but no c3po-native binary was found")
                self.log.info("Build it with: cargo build --release --manifest-path native/Cargo.toml")
                sys.exit(2)
        elif engine == 'python':
            if binary:
                self.log.info("Native engine available but --engine=python forces the pure Python path")
        elif args['enable_semantic_markers']:
            self.log.info("Semantic marking is a pure Python feature, using the Python engine")
        else:
            use_native = binary is not None
            if not use_native:
                self.log.info("Native engine not found, using the pure Python path "
                              "(build it for a ~100x speedup: "
                              "cargo build --release --manifest-path native/Cargo.toml)")
        self.log.info(f"Engine: {'native' if use_native else 'python'}")
        self.log.print_separator()

        if use_native:
            success, message, code = native.run(
                args['input_file'], args['output_file'], args
            )
            self.log.print_separator()
            if success:
                self.log.success(f"✓ {message}")
            else:
                self.log.error(f"× {message}")
            self.log.print_separator()
            sys.exit(code)

        # Perform conversion
        stats_out = {}
        start_time = time.time()
        success, message = self.converter.convert(
            args['input_file'],
            args['output_file'],
            verify=args['verify'],
            max_workers=args['max_workers'],
            debug=args['debug'],
            enable_semantic_markers=args['enable_semantic_markers'],
            rules=parse_rule_spec(args['rules']),
            # Same mapping as native/src/main.rs, so `--blank-lines=keep` means
            # the same thing whichever engine runs.
            keep_blank_lines=args['blank_lines'] in ('keep', 'keep-blank'),
            stats_out=stats_out,
        )
        
        # Display results
        elapsed = time.time() - start_time
        if success and (args['stats'] or args['stats_json']):
            # Same shape as the native engine's report, so a caller can compare
            # the two engines without parsing two different formats.
            detail = stats_out.get('rules_detail', {})
            input_bytes = stats_out.get('input_bytes', 0)
            output_bytes = stats_out.get('output_bytes', 0)
            megabytes_per_second = (
                input_bytes / 1024 / 1024 / elapsed if elapsed > 0 else 0.0)
            self.log.info(
                f"  input: {input_bytes} bytes -> output: {output_bytes} bytes "
                f"({input_bytes - output_bytes} removed, {elapsed:.4f}s, "
                f"{megabytes_per_second:.1f} MB/s)")
            for name in RULE_NAMES:
                self.log.info(f"  {name}: {detail.get(name, 0)}")
            if args['stats_json']:
                payload = {
                    'input_bytes': input_bytes,
                    'output_bytes': output_bytes,
                    'removed_bytes': input_bytes - output_bytes,
                    'elapsed_seconds': round(elapsed, 6),
                    'megabytes_per_second': round(megabytes_per_second, 2),
                    'engine': 'python',
                    'rules_detail': detail,
                }
                try:
                    with open(args['stats_json'], 'w', encoding='utf-8') as handle:
                        json.dump(payload, handle, indent=2)
                        handle.write('\n')
                except IOError as exc:
                    self.log.warning(f"Cannot write {args['stats_json']}: {exc}")
        self.log.print_separator()
        if success:
            self.log.success(f"✓ {message}")
            self.log.success(f"Processing time: {self.file.format_time(elapsed)}")
        else:
            self.log.error(f"× {message}")
        self.log.print_separator()
        
        # Return status code
        sys.exit(0 if success else 1)

# Create converter instance
config = ConfigManager()
log = LogManager()
file_handler = FileHandler(log)
processor = TextProcessor(config, log)
validator = ContentValidator(config, log)
error_handler = ErrorHandler(log)
converter = Converter(config, log, file_handler, processor, validator, error_handler)

# Replace original function call
def convert_info_to_text_with_progress(input_file, output_file, verify=True, chunk_size=1024 * 1024, max_workers=None, debug=False, enable_semantic_markers=False, rules=None, keep_blank_lines=False):
    return converter.convert(input_file, output_file, verify, chunk_size, max_workers, debug, enable_semantic_markers, rules, keep_blank_lines)

def main():
    """Main program entry"""
    app = Application()
    # `run()` signals the exit status through `sys.exit`, the same way the
    # published version did.
    app.run()

if __name__ == "__main__":
    main()
