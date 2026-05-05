#!/bin/bash
set -e

echo "═══════════════════════════════════════════════════════════════════════════════"
echo "  GAC Motor GCC Import Forecasting — Netlify Build Script"
echo "═══════════════════════════════════════════════════════════════════════════════"
echo ""

# Upgrade pip
echo "📦 Upgrading pip..."
pip install --upgrade pip

# Install Python dependencies
echo "📦 Installing dependencies..."
pip install -r requirements.txt

# Install CmdStan for Prophet (required for cmdstanpy)
echo "📦 Installing CmdStan..."
python -c "import cmdstanpy; cmdstanpy.install_cmdstan()"

# Run the build dashboard script
echo "🔨 Building dashboard..."
python -m src.build_dashboard

# Create _redirects file for SPA routing
echo "_redirects file already created in build_dashboard.py"

echo ""
echo "✅ Build complete! Output directory: public/"
echo "═══════════════════════════════════════════════════════════════════════════════"
