# GitHub Upload Guide

Target account: `https://github.com/cly7-hub`

Because this environment does not currently provide `git` or `gh`, the simplest upload path is GitHub web upload.

## Option A: GitHub Web Upload

1. Open GitHub and sign in to `cly7-hub`.
2. Create a new repository named `ml-cv-industrial-ai-portfolio`.
3. Do not initialize it with another README, because this package already includes one.
4. Upload all files from this folder or upload the generated ZIP after extracting it locally.
5. Commit with a message such as:

```text
Add ML and industrial computer vision portfolio projects
```

## Option B: Command Line After Installing Git

```bash
git init
git add .
git commit -m "Add ML and industrial computer vision portfolio projects"
git branch -M main
git remote add origin https://github.com/cly7-hub/ml-cv-industrial-ai-portfolio.git
git push -u origin main
```

## Suggested Repository Description

Machine learning, computer vision, and industrial AI portfolio projects covering YOLOv8 counting, surface defect detection, structured data modeling, product price prediction, and predictive maintenance.

