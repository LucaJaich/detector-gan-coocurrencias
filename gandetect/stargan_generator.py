"""Generador de StarGAN (Choi et al., 2018), escrito a partir de la descripción del paper.

Lo usamos solo para *producir* caras falsas con el generador preentrenado que publican los
autores de StarGAN (como hicieron Nataraj et al.). Arquitectura (apéndice de StarGAN):

    entrada: imagen RGB + 5 canales con la etiqueta objetivo (repetida en cada píxel)
    conv 7x7 64, conv 4x4 stride 2 128, conv 4x4 stride 2 256   (baja la resolución x4)
    6 bloques residuales de 256
    conv traspuesta 4x4 stride 2 128, conv traspuesta 4x4 stride 2 64   (la vuelve a subir)
    conv 7x7 3 + tanh   ->  imagen en [-1, 1]

Todas las capas (menos la última) llevan InstanceNorm y ReLU. El orden de las capas dentro de
`self.main` tiene que coincidir con el del archivo .ckpt, que guarda los pesos por posición.

Prueba rápida (3 caras, sus 9 versiones falsas, en una imagen):
    python -m gandetect.stargan_generator
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

ATTRS = ["Black_Hair", "Blond_Hair", "Brown_Hair", "Male", "Young"]
HAIR = [0, 1, 2]  # posiciones de los colores de pelo en ATTRS
MALE, YOUNG = 3, 4

# Los 9 cambios: 5 simples y 4 combinaciones (el paper no dice qué combinaciones usó).
EDITS = {
    "pelo_negro": ["Black_Hair"],
    "pelo_rubio": ["Blond_Hair"],
    "pelo_castano": ["Brown_Hair"],
    "genero": ["Male"],
    "edad": ["Young"],
    "genero+edad": ["Male", "Young"],
    "pelo_negro+genero": ["Black_Hair", "Male"],
    "pelo_rubio+edad": ["Blond_Hair", "Young"],
    "pelo_castano+genero+edad": ["Brown_Hair", "Male", "Young"],
}


def _norm(c: int) -> nn.InstanceNorm2d:
    return nn.InstanceNorm2d(c, affine=True, track_running_stats=True)


class ResidualBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1, bias=False), _norm(c), nn.ReLU(True),
            nn.Conv2d(c, c, 3, 1, 1, bias=False), _norm(c),
        )

    def forward(self, x):
        return x + self.main(x)


class StarGANGenerator(nn.Module):
    def __init__(self, conv_dim: int = 64, c_dim: int = 5, repeat_num: int = 6):
        super().__init__()
        layers = [nn.Conv2d(3 + c_dim, conv_dim, 7, 1, 3, bias=False), _norm(conv_dim), nn.ReLU(True)]
        c = conv_dim
        for _ in range(2):
            layers += [nn.Conv2d(c, c * 2, 4, 2, 1, bias=False), _norm(c * 2), nn.ReLU(True)]
            c *= 2
        layers += [ResidualBlock(c) for _ in range(repeat_num)]
        for _ in range(2):
            layers += [nn.ConvTranspose2d(c, c // 2, 4, 2, 1, bias=False), _norm(c // 2), nn.ReLU(True)]
            c //= 2
        layers += [nn.Conv2d(c, 3, 7, 1, 3, bias=False), nn.Tanh()]
        self.main = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        lab = labels.view(labels.size(0), labels.size(1), 1, 1).expand(-1, -1, x.size(2), x.size(3))
        return self.main(torch.cat([x, lab], dim=1))


def load_pretrained(path: str | Path, device: torch.device) -> StarGANGenerator:
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = StarGANGenerator()
    missing, unexpected = net.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.endswith("num_batches_tracked")]  # no existe en .ckpt viejos
    if missing or unexpected:
        raise RuntimeError(f"Los pesos no coinciden con la arquitectura. Faltan: {missing[:5]} | Sobran: {unexpected[:5]}")
    # Modo "train" a propósito: así InstanceNorm normaliza con las estadísticas de cada imagen,
    # como en el código de prueba de StarGAN (que nunca pasa el generador a modo eval).
    # Como generamos dentro de torch.no_grad(), nada se entrena.
    return net.to(device).train()


def read_attributes(attr_file: Path) -> list[tuple[str, list[int]]]:
    """Lee list_attr_celeba.txt y devuelve [(archivo, [0/1 para cada uno de ATTRS])]."""
    lines = attr_file.read_text().splitlines()
    names = lines[1].split()
    cols = [names.index(a) + 1 for a in ATTRS]  # +1 porque la primera columna es el archivo
    return [(parts[0], [int(parts[c] == "1") for c in cols]) for parts in (l.split() for l in lines[2:])]


def stargan_test_split(attr_file: Path) -> list[tuple[str, list[int]]]:
    """Las caras de test de StarGAN: mezcla con semilla 1234 y toma las primeras 1.999."""
    items = read_attributes(attr_file)
    random.Random(1234).shuffle(items)
    return items[:1999]


def target_labels(orig: list[int], edit: list[str]) -> list[int]:
    """Etiqueta objetivo: el color de pelo pedido reemplaza al actual; género y edad se invierten."""
    lab = list(orig)
    for a in edit:
        i = ATTRS.index(a)
        if i in HAIR:
            for h in HAIR:
                lab[h] = int(h == i)
        else:
            lab[i] = 1 - lab[i]
    return lab


def load_face(path: Path) -> np.ndarray:
    """Recorte central de 178x178 y achicado a 128x128, como StarGAN."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        left, top = (w - 178) // 2, (h - 178) // 2
        im = im.crop((left, top, left + 178, top + 178)).resize((128, 128), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)


@torch.no_grad()
def generate(net, face: np.ndarray, labels: list[list[int]], device) -> np.ndarray:
    """Una cara (128x128x3 uint8) y N etiquetas -> N caras falsas (N x 128 x 128 x 3 uint8)."""
    x = torch.tensor(face).permute(2, 0, 1).float().div(255).sub(0.5).div(0.5)
    x = x.unsqueeze(0).expand(len(labels), -1, -1, -1).to(device)
    y = net(x, torch.tensor(labels, dtype=torch.float32, device=device))
    return y.clamp(-1, 1).add(1).div(2).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()


def main():
    from .model import pick_device

    p = argparse.ArgumentParser(description="Genera una imagen de ejemplo con 3 caras y sus 9 versiones falsas")
    p.add_argument("--descargas", default="datos/stargan_descargas")
    p.add_argument("--salida", default="resultados/stargan_ejemplos.png")
    p.add_argument("--dispositivo", default="auto")
    args = p.parse_args()

    root = Path(args.descargas)
    attr_file = next(root.rglob("list_attr_celeba.txt"))
    images_dir = attr_file.parent / "images"
    device = pick_device(args.dispositivo)
    net = load_pretrained(next(root.rglob("*-G.ckpt")), device)

    rows = []
    for name, orig in stargan_test_split(attr_file)[:3]:
        face = load_face(images_dir / name)
        fakes = generate(net, face, [target_labels(orig, e) for e in EDITS.values()], device)
        rows.append(np.concatenate([face, *fakes], axis=1))
    out = Path(args.salida)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows, axis=0)).save(out)
    print("Columnas: original, " + ", ".join(EDITS))
    print(f"Guardado en {out}")


if __name__ == "__main__":
    main()
