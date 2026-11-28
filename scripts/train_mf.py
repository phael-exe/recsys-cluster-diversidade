"""CLI de treinamento e avaliação de modelos de Fatoração de Matrizes no ML-32M."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from recsys_ml32m.data import load_prepared_dataset
from recsys_ml32m.evaluation import evaluate_model
from recsys_ml32m.plots import plot_metric_curves, plot_training_histories
from recsys_ml32m.presets import ALL_MODEL_NAMES, RATING_MODELS, build_tuned_models, parameter_table_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Treina e avalia modelos de fatoração de matrizes no pacote preparado do MovieLens 32M."
    )
    parser.add_argument(
        "--zip-path",
        type=Path,
        default=Path("data/ml32m_preparado_ee1cff3601a62ff7.zip"),
        help="Caminho para ml32m_preparado_*.zip ou diretório extraído.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/mf_run"),
        help="Diretório de saída para métricas, gráficos e embeddings.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(ALL_MODEL_NAMES),
        choices=list(ALL_MODEL_NAMES),
        help="Lista de modelos/baselines para treinar e avaliar.",
    )
    parser.add_argument("--pilot-users", type=int, default=None, help="Número de usuários no modo piloto.")
    parser.add_argument("--n-factors", type=int, default=None, help="Sobrescreve k dos modelos (padrão calibrado por modelo).")
    parser.add_argument("--epochs", type=int, default=None, help="Sobrescreve máximo de épocas (padrão calibrado por modelo).")
    parser.add_argument("--patience", type=int, default=None, help="Sobrescreve paciência do early stopping.")
    parser.add_argument("--lr", type=float, default=None, help="Sobrescreve taxa de aprendizado inicial.")
    parser.add_argument("--batch-size", type=int, default=65536, help="Tamanho do mini-lote na GPU/CPU.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Dispositivo PyTorch.")
    parser.add_argument("--eval-test", action="store_true", help="Também avalia no conjunto de teste congelado.")
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    parameter_table_df().to_csv(args.output_dir / "hiperparametros_justificativas.csv", index=False)

    print(f"Carregando dados de: {args.zip_path} (pilot_users={args.pilot_users})")
    dataset = load_prepared_dataset(
        args.zip_path,
        pilot_users=args.pilot_users,
        include_test=args.eval_test,
        seed=args.seed,
    )
    print(
        f"Base carregada | usuários={dataset.n_users:,} | filmes={dataset.n_items:,} | "
        f"treino={dataset.total_train_ratings:,} | val_eval_users={len(dataset.validation.eval_users):,}"
    )

    models = build_tuned_models(
        names=args.models,
        batch_size=args.batch_size,
        device=args.device,
        seed=args.seed,
        n_factors_override=args.n_factors,
        epochs_override=args.epochs,
        patience_override=args.patience,
        lr_override=args.lr,
    )

    val_summaries: list[dict] = []
    val_curves: list[pd.DataFrame] = []
    test_summaries: list[dict] = []
    test_curves: list[pd.DataFrame] = []
    histories: dict[str, dict[str, list[float]]] = {}

    for model in models:
        print(f"\n=== Treinando {model.name} ===")
        history = model.fit(dataset)
        histories[model.name] = history

        model_dir = args.output_dir / "models" / model.name
        model.save_artifacts(model_dir, dataset, extra={"history": history})

        is_rating_model = model.name in RATING_MODELS
        val_summary, val_curve = evaluate_model(
            model,
            dataset,
            split=dataset.validation,
            compute_rating_err=is_rating_model,
        )
        val_summary = {"model": model.name, **val_summary}
        val_summaries.append(val_summary)
        val_curves.append(val_curve)
        print("Validação:", json.dumps(val_summary, indent=2, ensure_ascii=False))

        if args.eval_test and dataset.test is not None:
            test_summary, test_curve = evaluate_model(
                model,
                dataset,
                split=dataset.test,
                compute_rating_err=is_rating_model,
            )
            test_summary = {"model": model.name, **test_summary}
            test_summaries.append(test_summary)
            test_curves.append(test_curve)

    summary_df = pd.DataFrame(val_summaries)
    curves_df = pd.concat(val_curves, ignore_index=True)
    summary_df.to_csv(args.output_dir / "summary_validacao.csv", index=False)
    curves_df.to_csv(args.output_dir / "curves_validacao.csv", index=False)
    plot_training_histories(histories, args.output_dir / "convergencia_validacao.png")
    plot_metric_curves(
        curves_df,
        args.output_dir / "curvas_validacao_mf.png",
        title="Modelos MF — Validação ML-32M (N = 1..10)",
    )

    if test_summaries:
        pd.DataFrame(test_summaries).to_csv(args.output_dir / "summary_teste.csv", index=False)
        test_curves_df = pd.concat(test_curves, ignore_index=True)
        test_curves_df.to_csv(args.output_dir / "curves_teste.csv", index=False)
        plot_metric_curves(
            test_curves_df,
            args.output_dir / "curvas_teste_mf.png",
            title="Modelos MF — Teste ML-32M (N = 1..10)",
        )

    print(f"\nResultados salvos em: {args.output_dir}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
