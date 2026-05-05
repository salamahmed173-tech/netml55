# ============================================================
# push_to_github.ps1
# Run this file from PowerShell inside c:\Users\user\netML
# ============================================================

Write-Host "=== GAC Motor netML — Push to GitHub ===" -ForegroundColor Cyan

# 1. Initialize git repo (safe if already initialized)
git init

# 2. Set user identity
git config user.email "salamahmed173@gmail.com"
git config user.name  "salamahmed173-tech"

# 3. Set remote (remove first if it already exists)
git remote remove origin 2>$null
git remote add origin https://github.com/salamahmed173-tech/netml.git

# 4. Stage everything
git add .

# 5. Show what will be committed
Write-Host "`n--- Files staged for commit ---" -ForegroundColor Yellow
git status --short

# 6. Commit
git commit -m "feat: netML forecasting project

- build_dashboard.py, data_sources.py, forecast.py
- netlify.toml, runtime.txt, requirements.txt
- README.md, .gitignore"

# 7. Rename branch to main (GitHub default)
git branch -M main

# 8. Push
Write-Host "`n--- Pushing to GitHub ---" -ForegroundColor Green
git push -u origin main

Write-Host "`n=== Done! Visit: https://github.com/salamahmed173-tech/netml ===" -ForegroundColor Cyan
