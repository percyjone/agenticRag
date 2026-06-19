import json
from typing import List, Dict, Any, Optional
from config.settings import DOC_MANIFEST_PATH


class DocManager:
    """Manages the manifest of uploaded documents and their metadata."""

    def __init__(self):
        self.manifest_path = DOC_MANIFEST_PATH
        self._ensure_manifest()

    def _ensure_manifest(self):
        if not self.manifest_path.exists():
            self.manifest_path.write_text("[]", encoding="utf-8")

    def _load(self) -> List[Dict[str, Any]]:
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save(self, data: List[Dict[str, Any]]):
        with open(self.manifest_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def add_document(
        self,
        filename: str,
        doc_type: str = "Other",
        page_count: int = 0,
        storage_path: str = "vectorless",
    ) -> Dict[str, Any]:
        manifest = self._load()
        entry = {
            "filename": filename,
            "doc_type": doc_type,
            "page_count": page_count,
            "storage_path": storage_path,
            "department": doc_type,
        }
        # Remove old entry for same file if exists
        manifest = [d for d in manifest if d["filename"] != filename]
        manifest.append(entry)
        self._save(manifest)
        return entry

    def remove_document(self, filename: str):
        manifest = self._load()
        manifest = [d for d in manifest if d["filename"] != filename]
        self._save(manifest)

    def update_doc_type(self, filename: str, doc_type: str):
        manifest = self._load()
        for d in manifest:
            if d["filename"] == filename:
                d["doc_type"] = doc_type
                d["department"] = doc_type
                break
        self._save(manifest)

    def get_all(self) -> List[Dict[str, Any]]:
        return self._load()

    def get_by_filename(self, filename: str) -> Optional[Dict[str, Any]]:
        manifest = self._load()
        for d in manifest:
            if d["filename"] == filename:
                return d
        return None

    def get_by_type(self, doc_type: str) -> List[Dict[str, Any]]:
        manifest = self._load()
        return [d for d in manifest if d["doc_type"] == doc_type]
