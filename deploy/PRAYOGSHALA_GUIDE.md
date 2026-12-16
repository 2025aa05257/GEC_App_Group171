# Deploying GrammarLens on the Prayogshala GPU Lab (JupyterLab)

**Who:** done once by one member (Kadar), after all four members have pushed their commits.
**Time:** about 15–25 minutes; most of it is the first model download (~1.5 GB).

## Steps
1. Log in to Prayogshala and open **JupyterLab** with a **GPU** kernel or server.
2. Upload `deploy/Prayogshala_Deploy.ipynb` (upload button ↑), or open it from the cloned repo.
3. In cell 2, set `REPO_URL` to the team GitHub repo. For a private repo, git asks for a username and password: use your GitHub username and a *Personal Access Token* (GitHub → Settings → Developer settings → Tokens), not your GitHub password.
   *Alternative:* upload `GEC_App_Group171.zip` to your home folder and set `USE_ZIP = True`.
4. **Run → Run All Cells**, or run them one by one with Shift+Enter.
5. In step 8, click the link **"Open GrammarLens web app"**. It opens `…/proxy/5000/` in a new tab.
   If you get a 404, the lab lacks *jupyter-server-proxy*. Run `!pip install --user jupyter-server-proxy`, restart your server (File → Hub Control Panel → Stop My Server → Start), and run steps 4–8 again.
   If the proxy is still not available, use cell 8b, which shows the app's results inside the notebook.
6. Stop the server with step 9 when done.

## Screenshots to take (save as PNG in `screenshots/prayogshala/`)
| # | File name | What to capture |
|---|---|---|
| P1 | `P1_jupyterlab_gpu_check.png` | Step 1 output: `nvidia-smi` table, "CUDA available: True", GPU name. Keep your username / the Prayogshala URL visible. |
| P2 | `P2_git_clone_log.png` | Step 2 output: the `git log` lines showing commits from all four members |
| P3 | `P3_models_on_gpu.png` | Step 4: "Device: cuda" and the table of 10 corrected illustrative sentences |
| P4 | `P4_evaluation_gpu.png` | Step 5: metrics table (P, R, F0.5, GLEU …) and its run time |
| P5 | `P5_flask_running_api.png` | Steps 6–7: health check showing `'device': 'cuda'`, and the JSON from POST /correct |
| P6 | `P6_web_ui_prayogshala.png` | The web UI opened through `…/proxy/5000/` after clicking **Load sample sentences → Check Grammar** (address bar visible) |
| P7 | `P7_web_ui_context_examples.png` | The web UI with the context-dependent examples from cell 8b, typed into the text box |
| P8 | `P8_github_contributors.png` | GitHub repo → **Insights → Contributors** (or the commit list) showing all four members |

On Windows, take a screenshot with **Win + Shift + S**, then paste it into Paint and save as PNG.

## After deployment (final commit by Kadar)
```bash
# inside your local clone of the repo
mkdir -p screenshots/prayogshala
# copy P1..P8 PNGs there, and save the executed notebook from JupyterLab
#   (File > Download) as deploy/Prayogshala_Deploy_executed.ipynb
git add screenshots/prayogshala deploy/Prayogshala_Deploy_executed.ipynb
git commit -m "Add Prayogshala GPU deployment screenshots and executed notebook"
git push
```
Then paste the screenshots into **Appendix C** of the report (`report/Group171_GEC_Technical_Report.docx`) and commit the updated report as well.

## Troubleshooting
* **`pip install` permission error:** the notebook already uses `--user`. If it still fails, create a venv: `!python -m venv ~/gecenv`, then select that kernel.
* **Hugging Face download blocked:** copy `~/.cache/huggingface` from a laptop where the app already ran (zip it, upload it, unzip it to the same path).
* **Java missing:** the LanguageTool engine is skipped automatically. The other four engines still run.
* **CUDA out of memory:** another user may be using the GPU. Restart the kernel, or set `os.environ["GEC_DEVICE"]="cpu"` at the top.
* **Port 5000 already in use:** change `PORT = 5000` in step 6 (e.g. to 5050). The link in step 8 follows automatically.
