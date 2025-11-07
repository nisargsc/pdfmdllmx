"""Post-processing services for cleaning and enhancing Markdown output."""

import re
from typing import Optional, Callable
from dataclasses import dataclass, field


@dataclass
class CleaningRule:
    """Represents a single cleaning rule for markdown text."""

    name: str
    pattern: re.Pattern | str
    replacement: str
    description: str
    enabled: bool = True

    def apply(self, text: str) -> str:
        """Apply this cleaning rule to the text."""
        if not self.enabled:
            return text

        if isinstance(self.pattern, str):
            return text.replace(self.pattern, self.replacement)
        else:
            return self.pattern.sub(self.replacement, text)


@dataclass
class PostProcessorConfig:
    """Configuration for markdown post-processing."""

    # Remove HTML break tags
    remove_br_tags: bool = True

    # Remove picture placeholder markers
    remove_picture_placeholders: bool = True

    # Remove excessive blank lines (more than 2 consecutive)
    normalize_blank_lines: bool = True

    # Remove trailing whitespace from lines
    remove_trailing_whitespace: bool = True

    # Normalize table spacing
    normalize_tables: bool = True

    # Custom cleaning rules
    custom_rules: list[CleaningRule] = field(default_factory=list)


class MarkdownCleaner:
    """Service for cleaning markdown text using configurable rules."""

    def __init__(self, config: Optional[PostProcessorConfig] = None):
        """
        Initialize the markdown cleaner.

        Args:
            config: Post-processor configuration. If None, uses defaults.
        """
        self.config = config or PostProcessorConfig()
        self._rules = self._build_rules()

    def _build_rules(self) -> list[CleaningRule]:
        """Build the list of cleaning rules based on configuration."""
        rules = []

        # Remove <br> tags (all variations)
        if self.config.remove_br_tags:
            rules.append(
                CleaningRule(
                    name="remove_br_tags",
                    pattern=re.compile(r"<br\s*/?\s*>", re.IGNORECASE),
                    replacement="",
                    description="Remove HTML break tags",
                )
            )

        # Remove picture placeholder markers
        if self.config.remove_picture_placeholders:
            rules.append(
                CleaningRule(
                    name="remove_picture_placeholders",
                    pattern=re.compile(
                        r"\*\*==>.*?picture.*?intentionally omitted.*?<==\*\*",
                        re.IGNORECASE | re.DOTALL,
                    ),
                    replacement="",
                    description="Remove picture placeholder markers",
                )
            )

        # Normalize excessive blank lines
        if self.config.normalize_blank_lines:
            rules.append(
                CleaningRule(
                    name="normalize_blank_lines",
                    pattern=re.compile(r"\n{3,}"),
                    replacement="\n\n",
                    description="Normalize excessive blank lines to max 2",
                )
            )

        # Remove trailing whitespace
        if self.config.remove_trailing_whitespace:
            rules.append(
                CleaningRule(
                    name="remove_trailing_whitespace",
                    pattern=re.compile(r"[ \t]+$", re.MULTILINE),
                    replacement="",
                    description="Remove trailing whitespace from lines",
                )
            )

        # Clean up table formatting
        if self.config.normalize_tables:
            # Remove empty table cells with just whitespace and pipes
            rules.append(
                CleaningRule(
                    name="clean_empty_table_cells",
                    pattern=re.compile(r"\|(\s*<br\s*/?\s*>\s*)+\|"),
                    replacement="|",
                    description="Clean empty table cells",
                )
            )

        # Add custom rules
        rules.extend(self.config.custom_rules)

        return rules

    def clean(self, text: str) -> str:
        """
        Apply all enabled cleaning rules to the markdown text.

        Args:
            text: Raw markdown text to clean

        Returns:
            Cleaned markdown text
        """
        cleaned_text = text

        for rule in self._rules:
            if rule.enabled:
                cleaned_text = rule.apply(cleaned_text)

        # Final cleanup: ensure file ends with single newline
        cleaned_text = cleaned_text.rstrip() + "\n"

        return cleaned_text

    def add_rule(self, rule: CleaningRule) -> None:
        """
        Add a custom cleaning rule.

        Args:
            rule: Custom cleaning rule to add
        """
        self._rules.append(rule)

    def disable_rule(self, rule_name: str) -> None:
        """
        Disable a specific cleaning rule by name.

        Args:
            rule_name: Name of the rule to disable
        """
        for rule in self._rules:
            if rule.name == rule_name:
                rule.enabled = False
                break

    def enable_rule(self, rule_name: str) -> None:
        """
        Enable a specific cleaning rule by name.

        Args:
            rule_name: Name of the rule to enable
        """
        for rule in self._rules:
            if rule.name == rule_name:
                rule.enabled = True
                break

    def get_rules(self) -> list[CleaningRule]:
        """Get the list of all cleaning rules."""
        return self._rules.copy()


class MarkdownPostProcessor:
    """
    Main post-processor service for markdown documents.

    Orchestrates cleaning and enhancement operations on markdown text.
    """

    def __init__(
        self,
        config: Optional[PostProcessorConfig] = None,
        custom_processors: Optional[list[Callable[[str], str]]] = None,
    ):
        """
        Initialize the post-processor.

        Args:
            config: Post-processor configuration
            custom_processors: List of custom processing functions
        """
        self.config = config or PostProcessorConfig()
        self.cleaner = MarkdownCleaner(self.config)
        self.custom_processors = custom_processors or []

    def process(self, markdown_text: str) -> str:
        """
        Process markdown text through all cleaning and enhancement steps.

        Args:
            markdown_text: Raw markdown text from PDF conversion

        Returns:
            Processed and cleaned markdown text
        """
        # Step 1: Apply markdown cleaner
        processed = self.cleaner.clean(markdown_text)

        # Step 2: Apply custom processors
        for processor_func in self.custom_processors:
            processed = processor_func(processed)

        return processed

    def add_custom_processor(self, processor: Callable[[str], str]) -> None:
        """
        Add a custom processing function.

        Args:
            processor: Function that takes markdown text and returns processed text
        """
        self.custom_processors.append(processor)

    def get_stats(self, original: str, processed: str) -> dict[str, int]:
        """
        Get statistics about the cleaning process.

        Args:
            original: Original markdown text
            processed: Processed markdown text

        Returns:
            Dictionary with statistics
        """
        return {
            "original_length": len(original),
            "processed_length": len(processed),
            "chars_removed": len(original) - len(processed),
            "original_lines": original.count("\n"),
            "processed_lines": processed.count("\n"),
            "lines_removed": original.count("\n") - processed.count("\n"),
        }


def create_default_postprocessor() -> MarkdownPostProcessor:
    """
    Create a post-processor with default configuration.

    Returns:
        Configured MarkdownPostProcessor instance
    """
    config = PostProcessorConfig(
        remove_br_tags=True,
        remove_picture_placeholders=True,
        normalize_blank_lines=True,
        remove_trailing_whitespace=True,
        normalize_tables=True,
    )
    return MarkdownPostProcessor(config)


def create_minimal_postprocessor() -> MarkdownPostProcessor:
    """
    Create a post-processor with minimal cleaning (only critical items).

    Returns:
        Configured MarkdownPostProcessor instance
    """
    config = PostProcessorConfig(
        remove_br_tags=True,
        remove_picture_placeholders=True,
        normalize_blank_lines=False,
        remove_trailing_whitespace=False,
        normalize_tables=False,
    )
    return MarkdownPostProcessor(config)
