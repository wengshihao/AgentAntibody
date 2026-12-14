from __future__ import annotations
import logging
import os
import threading
from pathlib import Path
from typing import Iterable, Iterator
import yaml
from agent_antibody.types import Antibody
logger = logging.getLogger(__name__)

def _str_presenter(dumper: yaml.Dumper, data: str):
    if '\n' in data:
        return dumper.represent_scalar('tag:yaml.org,2002:str', data, style='|')
    return dumper.represent_scalar('tag:yaml.org,2002:str', data)
yaml.add_representer(str, _str_presenter)

class AntibodyStore:

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._antibodies: dict[str, Antibody] = {}
        self._loaded = False

    @classmethod
    def load(cls, path: str | Path) -> 'AntibodyStore':
        s = cls(path)
        s.reload()
        return s

    def reload(self) -> None:
        with self._lock:
            self._antibodies = {}
            if not self.path.exists():
                self._loaded = True
                return
            with self.path.open('r', encoding='utf-8') as fh:
                raw = yaml.safe_load(fh) or {}
            entries = raw.get('antibodies', []) if isinstance(raw, dict) else raw
            if not isinstance(entries, list):
                raise ValueError(f'Antibody store at {self.path} is malformed: top-level `antibodies` must be a list, got {type(entries).__name__}')
            for entry in entries:
                ab = Antibody.model_validate(entry)
                if ab.name in self._antibodies:
                    raise ValueError(f'Duplicate antibody name in store: {ab.name}')
                self._antibodies[ab.name] = ab
            self._loaded = True
            logger.info('Loaded %d antibodies from %s', len(self._antibodies), self.path)

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {'version': 1, 'antibodies': [ab.model_dump(mode='json') for ab in self._antibodies.values()]}
            tmp = self.path.with_suffix(self.path.suffix + '.tmp')
            with tmp.open('w', encoding='utf-8') as fh:
                yaml.dump(payload, fh, sort_keys=False, allow_unicode=True, default_flow_style=False)
            os.replace(tmp, self.path)
            logger.debug('Saved %d antibodies to %s', len(self._antibodies), self.path)

    def __len__(self) -> int:
        return len(self._antibodies)

    def __iter__(self) -> Iterator[Antibody]:
        return iter(self._antibodies.values())

    def __contains__(self, name: str) -> bool:
        return name in self._antibodies

    def get(self, name: str) -> Antibody | None:
        return self._antibodies.get(name)

    def all(self) -> list[Antibody]:
        return list(self._antibodies.values())

    def add(self, antibody: Antibody, *, overwrite: bool=False) -> None:
        with self._lock:
            if antibody.name in self._antibodies and (not overwrite):
                raise ValueError(f'Antibody {antibody.name!r} already exists; pass overwrite=True')
            self._antibodies[antibody.name] = antibody

    def upsert(self, antibody: Antibody) -> None:
        self.add(antibody, overwrite=True)

    def remove(self, name: str) -> None:
        with self._lock:
            if name in self._antibodies:
                del self._antibodies[name]

    def extend(self, antibodies: Iterable[Antibody], *, overwrite: bool=False) -> None:
        with self._lock:
            for ab in antibodies:
                self.add(ab, overwrite=overwrite)
