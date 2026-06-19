import re
from typing import List, Dict, Any


def verify_citations(answer: str, sources: List[Dict[str, Any]]) -> bool:
    """
    Post-generation check: verify that every cited filename in the answer
    actually exists in the retrieved context set.
    Returns True if all citations are valid, False otherwise.
    """
    # Extract all (Source: ...) patterns
    citation_pattern = re.findall(
        r"\(Source:\s*([^,)]+)(?:,\s*page\s*(\d+))?\s*\)", answer, re.IGNORECASE
    )

    valid_filenames = set()
    for s in sources:
        fn = s.get("filename", "")
        if fn:
            valid_filenames.add(fn)
            # Also add without .pdf
            if fn.lower().endswith(".pdf"):
                valid_filenames.add(fn[:-4])
            valid_filenames.add(fn.lower())

    for cited_file, cited_page in citation_pattern:
        cited_clean = cited_file.strip().lower()
        # Remove .pdf if present
        if cited_clean.endswith(".pdf"):
            cited_clean_noext = cited_clean[:-4]
        else:
            cited_clean_noext = cited_clean

        found = False
        for vfn in valid_filenames:
            if cited_clean in vfn or cited_clean_noext in vfn or vfn in cited_clean:
                found = True
                break
        if not found:
            return False

    return True


def strip_invalid_citations(answer: str, sources: List[Dict[str, Any]]) -> str:
    """
    Remove citations that reference files not in the provided sources.
    """
    valid_filenames = set()
    for s in sources:
        fn = s.get("filename", "")
        if fn:
            valid_filenames.add(fn.lower())
            if fn.lower().endswith(".pdf"):
                valid_filenames.add(fn.lower()[:-4])

    def _replace_invalid(match):
        cited = match.group(1).strip().lower()
        if cited.endswith(".pdf"):
            cited = cited[:-4]
        for vfn in valid_filenames:
            if cited in vfn or vfn in cited:
                return match.group(0)
        return ""

    return re.sub(
        r"\(Source:\s*([^,)]+)(?:,\s*page\s*(\d+))?\s*\)",
        _replace_invalid,
        answer,
        flags=re.IGNORECASE,
    )
