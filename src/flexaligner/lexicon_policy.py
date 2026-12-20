"""One pronunciation policy for both API entry points and languages."""

from pathlib import Path

from .adapters.lexicon_file import PronouncingLexicon, load_lexicon, merge_lexicons
from .contracts import Language, LocalModelBundle
from .errors import ConfigurationError
from .language_validation import validate_lexicon_language
from .model_download import has_validated_system_dictionary


def resolve_lexicon(
    models: LocalModelBundle, language: Language, user_path: Path | None
) -> PronouncingLexicon:
    system = None
    if models.dictionary_path is not None and has_validated_system_dictionary(
        models, language=language
    ):
        system = load_lexicon(models.dictionary_path, source="system")
    user = load_lexicon(user_path, source="user") if user_path is not None else None
    if user is not None:
        validate_lexicon_language(user, language)
    if system is not None and user is not None:
        lexicon = merge_lexicons(system, user)
    elif system is not None:
        lexicon = system
    elif user is not None:
        lexicon = user
    else:
        raise ConfigurationError("A user or validated system lexicon is required")
    validate_lexicon_language(lexicon, language)
    return lexicon
