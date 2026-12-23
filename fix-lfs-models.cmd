@echo off
setlocal
cd /d "%~dp0"

echo == Git LFS setup for best/last models ==
git lfs install
if errorlevel 1 goto :err

echo.
echo == Track best/last model files with LFS ==
git lfs track "artifacts/saved_models/**/best_model.pt"
git lfs track "artifacts/saved_models/**/last_model.pt"
git lfs track "artifacts/saved_models/**/best_model.pth"
git lfs track "artifacts/saved_models/**/last_model.pth"
git add .gitattributes
if errorlevel 1 goto :err

echo.
echo == Remove model files from index only (keep local copies) and re-add as LFS pointers ==
git rm --cached -- "artifacts/saved_models/yolo11s/best_model.pt" "artifacts/saved_models/yolo11s/last_model.pt" "artifacts/saved_models/rtdetr_l/best_model.pt" "artifacts/saved_models/rtdetr_l/last_model.pt" "artifacts/saved_models/retinanet_r50_fpn/best_model.pth" "artifacts/saved_models/retinanet_r50_fpn/last_model.pth"
if errorlevel 1 goto :err

git add -- "artifacts/saved_models/yolo11s/best_model.pt" "artifacts/saved_models/yolo11s/last_model.pt" "artifacts/saved_models/rtdetr_l/best_model.pt" "artifacts/saved_models/rtdetr_l/last_model.pt" "artifacts/saved_models/retinanet_r50_fpn/best_model.pth" "artifacts/saved_models/retinanet_r50_fpn/last_model.pth"
if errorlevel 1 goto :err

echo.
echo == Remove any other tracked file over 100 MB from the index (keep local copy) ==
echo (Scanning via Git Bash...)
bash -lc "cd \"$(pwd)\"; git ls-files -z | while IFS= read -r -d '' f; do size=$(git cat-file -s \":$f\" 2>/dev/null || echo 0); if [ \"$size\" -gt 104857600 ]; then mb=$((size/1024/1024)); case \"$f\" in artifacts/saved_models/*/best_model.pt|artifacts/saved_models/*/last_model.pt|artifacts/saved_models/*/best_model.pth|artifacts/saved_models/*/last_model.pth) echo \"LFS_MODEL_OK: ${mb} MB  $f\" ;; *) echo \"OVER_100MB_REMOVING_FROM_COMMIT: ${mb} MB  $f\"; git rm --cached -- \"$f\" ;; esac; fi; done"
if errorlevel 1 (
  echo WARNING: bash scan failed or bash not found. Run fix-lfs-models.sh in Git Bash to scan/remove other ^>100MB files.
)

echo.
echo == Amend the pending commit (no message change) ==
git commit --amend --no-edit
if errorlevel 1 goto :err

echo.
echo == Verify ==
echo --- LFS files ---
git lfs ls-files
echo.
echo --- Commit files (name only) ---
git show --name-only --pretty=

echo.
echo Done. Local files were NOT deleted.
echo NOTE: This fixes only the latest commit. If an older unpushed commit contains a ^>100MB blob, push will still fail.
exit /b 0

:err
echo.
echo ERROR: a command failed. See output above.
exit /b 1
