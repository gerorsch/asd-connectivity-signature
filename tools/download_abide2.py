#!/usr/bin/env python3
"""
Baixa o dataset ABIDE II (dados RAW em formato BIDS) do bucket S3 público do
Preprocessed Connectomes Project / INDI, com acesso anônimo (sem conta AWS).

    Bucket : s3://fcp-indi/data/Projects/ABIDE2/RawData/
    Layout : ABIDEII-<SITE>/sub-<ID>/ses-1/{anat,func}/...  (BIDS)

------------------------------------------------------------------------
ATENÇÃO — ABIDE II não tem derivados pré-processados
------------------------------------------------------------------------
O ABIDE II NÃO possui os derivados pré-processados (rois_aal, func_preproc
etc.) publicados como o ABIDE I. Só os dados RAW estão disponíveis. Para
usar com os modelos deste projeto (que consomem séries temporais de ROI),
é necessário rodar um pipeline de pré-processamento (C-PAC ou fMRIPrep)
após o download, usando a mesma configuração do ABIDE I:
    pipeline: cpac | strategy: filt_global | atlas: rois_aal

Fluxo completo:
    1. python -m tools.download_abide2 --out-dir /data/ABIDE_II --modalities func
    2. rodar C-PAC com config filt_global + atlas AAL-116
    3. export ABIDE_ROOT=/data/ABIDE_II/cpac/filt_global/rois_aal

Ver também: docs/DATA.md, tools/download_abide.py (ABIDE I, stdlib-only).

------------------------------------------------------------------------
Dependências extras (não instaladas por padrão):
    uv pip install -e ".[download]"   # boto3 + tqdm
    # ou: pip install boto3 tqdm
------------------------------------------------------------------------
Uso:
    # Listar sites e número de sujeitos
    python -m tools.download_abide2 --list-sites

    # Ver o que seria baixado sem baixar (recomendado antes do download real)
    python -m tools.download_abide2 --out-dir ./ABIDE2 --modalities func --dry-run

    # Baixar só func de dois sites, 8 workers paralelos
    python -m tools.download_abide2 --out-dir ./ABIDE2 \\
        --sites NYU_1 KKI_1 --modalities func --workers 8

    # Baixar tudo (anat + func) de todos os sites
    python -m tools.download_abide2 --out-dir ./ABIDE2 --modalities all --workers 8

O script é resumível: arquivos já baixados com tamanho correto são pulados.

Alternativa via AWS CLI (sem este script):
    aws s3 sync --no-sign-request \\
        s3://fcp-indi/data/Projects/ABIDE2/RawData/ABIDEII-NYU_1/ ./ABIDE2/NYU_1/
"""

from __future__ import annotations

import argparse
import io
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import boto3
    from botocore import UNSIGNED
    from botocore.client import Config
    from botocore.exceptions import ClientError
except ImportError:
    sys.exit(
        "boto3 não encontrado. Instale com:\n"
        "  uv pip install -e '.[download]'\n"
        "  # ou: pip install boto3 tqdm"
    )

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

try:
    import pandas as pd
except ImportError:
    pd = None


BUCKET = "fcp-indi"
PREFIX = "data/Projects/ABIDE2/RawData/"

# Sites do ABIDE II conforme nomeados no bucket (sufixo de ABIDEII-<SITE>).
SITES = [
    "BNI_1",   # Barrow Neurological Institute
    "EMC_1",   # Erasmus University Medical Center
    "ETHZ_1",  # ETH Zürich
    "GU_1",    # Georgetown University
    "IP_1",    # Institut Pasteur / Robert Debré
    "IU_1",    # Indiana University
    "KKI_1",   # Kennedy Krieger Institute
    "KUL_3",   # KU Leuven
    "NYU_1",   # NYU Langone — amostra 1
    "NYU_2",   # NYU Langone — amostra 2
    "OHSU_1",  # Oregon Health & Science University
    "ONRC_2",  # Olin / Institute of Living
    "SDSU_1",  # San Diego State University
    "TCD_1",   # Trinity College Dublin
    "UCD_1",   # UC Davis
    "UCLA_1",  # UCLA
    "USM_1",   # University of Utah School of Medicine
]

MODALITY_DIRS = {"anat", "func"}


def _make_client():
    return boto3.client("s3", config=Config(signature_version=UNSIGNED))


def _site_prefix(site: str) -> str:
    return f"{PREFIX}ABIDEII-{site}/"


def _list_objects(s3, prefix: str):
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix):
        for obj in page.get("Contents", []):
            yield obj["Key"], obj["Size"]


def _keep_key(key: str, modalities: set) -> bool:
    if "all" in modalities:
        return True
    parts = key.split("/")
    if not any(p in MODALITY_DIRS for p in parts):
        return key.endswith((".tsv", ".json"))
    return any(m in parts for m in modalities)


def _local_path(out_dir: str, key: str) -> str:
    """Espelha a árvore do bucket a partir de RawData/ no diretório local."""
    rel = key[len(PREFIX):] if key.startswith(PREFIX) else key
    return os.path.join(out_dir, rel)


def _already_have(path: str, size: int) -> bool:
    return os.path.exists(path) and os.path.getsize(path) == size


def _download_one(s3, key: str, size: int, out_dir: str, dry_run: bool):
    dest = _local_path(out_dir, key)
    if _already_have(dest, size):
        return "skip", key, size
    if dry_run:
        return "would", key, size
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    try:
        s3.download_file(BUCKET, key, tmp)
        os.replace(tmp, dest)
        return "ok", key, size
    except ClientError as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        return "err", key, str(e)


def _list_sites_summary(s3, sites: list[str]) -> None:
    print(f"{'SITE':<12}{'SUJEITOS':>10}   participants.tsv")
    print("-" * 52)
    total = 0
    for site in sites:
        key = _site_prefix(site) + "participants.tsv"
        try:
            obj = s3.get_object(Bucket=BUCKET, Key=key)
            text = obj["Body"].read().decode("utf-8", errors="replace")
            n = max(0, len(text.strip().splitlines()) - 1)
            total += n
            print(f"{site:<12}{n:>10}   ok")
        except ClientError:
            print(f"{site:<12}{'?':>10}   (participants.tsv não encontrado)")
    print("-" * 52)
    print(f"{'TOTAL':<12}{total:>10}")


def _aggregate_phenotypic(s3, sites: list[str], out_dir: str) -> None:
    if pd is None:
        print("[info] pandas não instalado — pulando agregação do fenotípico.")
        return
    frames = []
    for site in sites:
        key = _site_prefix(site) + "participants.tsv"
        try:
            obj = s3.get_object(Bucket=BUCKET, Key=key)
            text = obj["Body"].read().decode("utf-8", errors="replace")
            df = pd.read_csv(io.StringIO(text), sep="\t")
            df.insert(0, "SITE", site)
            frames.append(df)
        except ClientError:
            print(f"[warn] participants.tsv ausente em {site}")
    if frames:
        os.makedirs(out_dir, exist_ok=True)
        out_csv = os.path.join(out_dir, "Phenotypic_ABIDE2_aggregated.csv")
        pd.concat(frames, ignore_index=True).to_csv(out_csv, index=False)
        print(f"[ok] Fenotípico agregado: {out_csv}")


def run(args: argparse.Namespace) -> None:
    s3 = _make_client()

    sites = args.sites if args.sites else SITES
    bad = [s for s in sites if s not in SITES]
    if bad:
        sys.exit(f"Site(s) inválido(s): {bad}\nDisponíveis: {', '.join(SITES)}")

    if args.list_sites:
        _list_sites_summary(s3, sites)
        return

    modalities = set(m.lower() for m in args.modalities)

    print(f"Coletando lista de arquivos em {len(sites)} site(s)...")
    targets: list[tuple[str, int]] = []
    for site in sites:
        for key, size in _list_objects(s3, _site_prefix(site)):
            if _keep_key(key, modalities):
                targets.append((key, size))

    n = len(targets)
    total_bytes = sum(sz for _, sz in targets)
    print(f"{n} arquivos selecionados (~{total_bytes / 1e9:.2f} GB).")
    if n == 0:
        print("Nada a fazer. Confira --sites / --modalities.")
        return

    if args.dry_run:
        print("\n[DRY-RUN] Exemplos do que seria baixado:")
        for key, sz in targets[:15]:
            print(f"  {sz/1e6:8.2f} MB  {key}")
        if n > 15:
            print(f"  ... e mais {n - 15} arquivos.")
        return

    _aggregate_phenotypic(s3, sites, args.out_dir)

    ok = skipped = errors = 0
    bar = tqdm(total=n, unit="file") if tqdm else None

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [
            pool.submit(_download_one, s3, key, sz, args.out_dir, False)
            for key, sz in targets
        ]
        for fut in as_completed(futs):
            status, key, info = fut.result()
            if status == "ok":
                ok += 1
            elif status == "skip":
                skipped += 1
            elif status == "err":
                errors += 1
                msg = f"[ERRO] {key}: {info}"
                (tqdm.write(msg) if bar else print(msg))
            if bar:
                bar.update(1)
            elif (ok + skipped + errors) % 50 == 0:
                print(f"  {ok+skipped+errors}/{n}  ok={ok} skip={skipped} err={errors}",
                      flush=True)

    if bar:
        bar.close()

    print(f"\nResumo: baixados={ok}  pulados={skipped}  erros={errors}")
    print(f"Dados em: {os.path.abspath(args.out_dir)}")
    print("\nPróximos passos:")
    print("  1. Rodar C-PAC (filt_global, atlas AAL-116) sobre os NIfTI baixados")
    print("  2. export ABIDE_ROOT=<out>/cpac/filt_global/rois_aal")
    print("  Ver docs/DATA.md para o fluxo completo.")


def _parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Baixa ABIDE II (raw BIDS) do bucket S3 público (acesso anônimo).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Ver tools/download_abide.py para ABIDE I (derivados pré-processados).",
    )
    p.add_argument("--out-dir", default="./ABIDE2",
                   help="Diretório de saída (default: ./ABIDE2)")
    p.add_argument("--sites", nargs="*", default=None,
                   help="Sites a baixar (default: todos). Ex.: NYU_1 KKI_1")
    p.add_argument("--modalities", nargs="+", default=["func"],
                   choices=["func", "anat", "all"],
                   help="Modalidades (default: func)")
    p.add_argument("--workers", type=int, default=6,
                   help="Downloads paralelos (default: 6)")
    p.add_argument("--dry-run", action="store_true",
                   help="Mostra o que seria baixado sem baixar nada")
    p.add_argument("--list-sites", action="store_true",
                   help="Lista os sites e o nº de sujeitos e sai")
    return p.parse_args(argv)


if __name__ == "__main__":
    try:
        run(_parse_args())
    except KeyboardInterrupt:
        sys.exit("\nInterrompido pelo usuário.")
