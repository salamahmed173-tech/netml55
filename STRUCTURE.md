# netML — Netlify-Ready Structure

## 📁 Project Structure

```
netML/
├── src/                          # Python source code (main package)
│   ├── __init__.py              # Package initialization
│   ├── data_sources.py          # Data loading & processing
│   └── build_dashboard.py       # Dashboard generation script
│
├── public/                       # Static output directory (published by Netlify)
│   ├── index.html               # Generated interactive dashboard
│   ├── forecast_12months.csv    # CSV forecast export
│   ├── _redirects               # SPA routing rules
│   └── robots.txt               # SEO robots config
│
├── netlify/                      # Netlify configuration
│   └── functions/               # Reserved for serverless functions
│
├── venv/                         # Virtual environment (local development)
│
├── build.sh                      # Build script for Netlify
├── netlify.toml                  # Netlify configuration
├── requirements.txt              # Python dependencies
├── runtime.txt                   # Python runtime version
├── README.md                     # Project documentation
└── .gitignore                    # Git ignore rules
```

## 🚀 Quick Start

### Local Development

```bash
# 1. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1   # Windows PowerShell

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the build script to generate dashboard
python -m src.build_dashboard

# 4. The dashboard will be generated in public/index.html
```

### Deploy to Netlify

**Option 1: Automatic (Recommended)**
1. Push to GitHub: `git push origin master`
2. Connect repo to [Netlify](https://app.netlify.com)
3. Netlify will automatically build using `netlify.toml`

**Option 2: Manual Deploy**
```bash
npm install -g netlify-cli
netlify deploy --dir=public --prod
```

**Option 3: Drag & Drop**
- Visit [app.netlify.com/drop](https://app.netlify.com/drop)
- Drag the `public/` folder to deploy

## 📊 What Gets Generated

The build process creates:

| File | Description |
|------|-------------|
| `index.html` | Interactive Plotly dashboard (self-contained) |
| `forecast_12months.csv` | 12-month forecast data export |
| `_redirects` | SPA routing configuration |
| `robots.txt` | SEO configuration |

## 🔧 Key Technologies

- **Prophet**: Time series forecasting with hyperparameter grid search
- **Plotly**: Interactive visualizations (client-side only)
- **Pandas/NumPy**: Data processing
- **Netlify**: Static hosting + build automation
- **Python 3.11**: Runtime environment

## 📝 Environment Variables (Netlify)

Set these in Netlify site settings if needed:

```
PYTHON_VERSION = 3.11
CMDSTAN = /opt/buildhome/.cmdstan/cmdstan
CMDSTANPY_CACHE_DIR = /opt/buildhome/.cmdstanpy
```

## 🔐 Data Sources

The forecasting pipeline uses verified public sources:

1. **CAAM** — China Association of Automobile Manufacturers
2. **Jato Dynamics** — GCC market intelligence
3. **GAC Official** — Investor relations & press releases
4. **GASTAT** — Saudi Arabian import statistics
5. **EIA** — Brent crude oil prices

## 📈 Forecast Methodology

- **Model**: FBProphet with quarterly seasonality
- **Grid Search**: 40+ hyperparameter combinations
- **Validation**: Walk-forward cross-validation (70/30 split)
- **Performance Metric**: RMSE minimization
- **Confidence**: 80% prediction intervals

## 📦 Dependencies

See [requirements.txt](requirements.txt) for complete list. Key packages:

- pandas, numpy
- plotly (interactive charts)
- prophet (time series forecasting)
- scikit-learn (RMSE calculation)
- cmdstanpy (Prophet backend)

## 🛠️ Development Workflow

```bash
# 1. Make changes to src/
# 2. Test locally
python -m src.build_dashboard

# 3. Check outputs in public/
# 4. Commit and push
git add .
git commit -m "description"
git push origin master

# 5. Netlify automatically rebuilds and deploys
```

## 📱 Browser Support

The dashboard works on:
- Chrome/Edge 90+
- Firefox 88+
- Safari 14+
- Mobile browsers (responsive design)

## 🔄 Manual Rebuild

To trigger a rebuild on Netlify without pushing code:
1. Go to [app.netlify.com](https://app.netlify.com)
2. Navigate to your site
3. Click "Deploys" → "Trigger deploy"

## 📞 Support

For issues with:
- **FBProphet**: [facebook.github.io/prophet](https://facebook.github.io/prophet)
- **Plotly**: [plotly.com/python](https://plotly.com/python)
- **Netlify**: [netlify.com/docs](https://netlify.com/docs)
