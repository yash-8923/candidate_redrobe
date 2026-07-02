"""
app.py — Gradio interface for HuggingFace Spaces.

Judges upload candidates.jsonl + job_description (md/txt/docx) → get ranked CSV back.
Model is loaded ONCE at startup (offline), reused across requests.
"""
import tempfile
import traceback

import gradio as gr

from rank import load_model, run

# ── Load model once at startup ────────────────────────────────────
print("Loading cross-encoder model at startup ...")
_MODEL = load_model()
print("Model ready.")


def rank_candidates(candidates_file, jd_file, test_n: int):
    if candidates_file is None:
        return None, "❌ Please upload a candidates.jsonl file."
    if jd_file is None:
        return None, "❌ Please upload a job description file (.md/.txt/.docx)."

    try:
        out_path = tempfile.mktemp(suffix=".csv", prefix="ranked_")
        run(
            candidates_path=candidates_file.name,
            jd_path=jd_file.name,
            output_path=out_path,
            test_n=int(test_n) if test_n else None,
            model=_MODEL,
        )

        import polars as pl
        df = pl.read_csv(out_path)
        preview = df.head(20).to_pandas().to_html(index=False)
        return out_path, f"✅ Done — {len(df)} candidates ranked.<br><br>{preview}"

    except Exception:
        return None, f"❌ Error:\n{traceback.format_exc()}"


with gr.Blocks(title="Candidate Ranker") as demo:
    gr.Markdown("## Intelligent Candidate Ranker\nUpload your candidate pool and job description to get a ranked shortlist.")

    with gr.Row():
        candidates_input = gr.File(label="candidates.jsonl", file_types=[".jsonl", ".gz"])
        jd_input         = gr.File(label="job_description", file_types=[".md", ".txt", ".docx"])

    test_n_input = gr.Number(
        label="Test mode — limit to first N candidates (leave blank for full run)",
        value=1000, precision=0
    )

    run_btn    = gr.Button("Run Ranking", variant="primary")
    output_csv = gr.File(label="Download ranked CSV")
    output_log = gr.HTML(label="Results preview")

    run_btn.click(
        fn=rank_candidates,
        inputs=[candidates_input, jd_input, test_n_input],
        outputs=[output_csv, output_log],
    )

if __name__ == "__main__":
    demo.launch()
