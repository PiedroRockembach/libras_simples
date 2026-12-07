"""
Acompanhamento visual dos treinos: uma linha por época com barra, métricas, melhor checkpoint,
contagem do early stopping e tempo restante; e o mesmo progresso em
~/.cache/claude-progress/<id>.json (lido pela barra do task-progress).

    prog = Progresso("treino modelo_sinais", total=150, paciencia=30)
    for ep in ...:
        prog.epoca(ep, {"perda": 0.81, "val top-1": 0.873}, melhorou=True, sem_melhora=0)
    prog.fim()

As linhas saem com flush, então `tail -f arquivo.log` mostra cada época assim que ela termina.
"""
import datetime
import json
import os
import re
import time
import unicodedata

LARGURA_BARRA = 24


def _hms(s):
    s = int(max(s, 0))
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def _fmt(nome, v):
    if isinstance(v, float) and ("top" in nome or "acc" in nome):
        return f"{nome} {v:6.1%}"
    return f"{nome} {v:.3f}" if isinstance(v, float) else f"{nome} {v}"


class Progresso:
    def __init__(self, nome, total, paciencia=None, unidade="ép"):
        self.nome, self.total, self.paciencia, self.unidade = nome, total, paciencia, unidade
        self.t0 = time.time()
        self.inicio = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        self.melhor_ep = None
        sem_acento = unicodedata.normalize("NFKD", f"libras-{nome}".lower()).encode("ascii", "ignore")
        ident = re.sub(r"[^a-z0-9]+", "-", sem_acento.decode()).strip("-")
        pasta = os.path.expanduser("~/.cache/claude-progress")
        try:
            os.makedirs(pasta, exist_ok=True)
            self.json = os.path.join(pasta, f"{ident}.json")
        except OSError:
            self.json = None
        print(f"\n== {nome}: até {total} {unidade}"
              + (f", para após {paciencia} sem melhora" if paciencia else "") + " ==", flush=True)
        self._gravar(0, "running")

    def epoca(self, ep, metricas, melhorou=False, sem_melhora=0):
        if melhorou:
            self.melhor_ep = ep
        decorrido = time.time() - self.t0
        por_ep = decorrido / ep
        # Pior caso: até o fim das épocas; com paciência, pode parar bem antes.
        restam = self.total - ep
        if self.paciencia:
            restam = min(restam, self.paciencia - sem_melhora)
        cheio = int(LARGURA_BARRA * ep / self.total)
        barra = "█" * cheio + "░" * (LARGURA_BARRA - cheio)
        partes = [f"[{barra}] {ep:3d}/{self.total}"]
        partes += [_fmt(k, v) for k, v in metricas.items()]
        partes.append("★ melhor" if melhorou else
                      f"melhor ép {self.melhor_ep}" if self.melhor_ep else "")
        if self.paciencia:
            partes.append(f"sem melhora {sem_melhora:2d}/{self.paciencia}")
        partes.append(f"{por_ep:4.1f}s/{self.unidade}  {_hms(decorrido)} (resta até ~{_hms(restam * por_ep)})")
        print(" | ".join(p for p in partes if p), flush=True)
        self._gravar(ep, "running")

    def fim(self, status="done"):
        self._gravar(self.total if status == "done" else None, status)

    def _gravar(self, feitos, status):
        if not self.json:
            return
        if feitos is None:
            feitos = getattr(self, "_ultimo", 0)
        self._ultimo = feitos
        agora = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        try:
            with open(self.json, "w") as f:
                json.dump({"name": self.nome, "done": feitos, "total": self.total,
                           "unit": "épocas", "started_at": self.inicio, "updated_at": agora,
                           "status": status}, f)
        except OSError:
            pass
