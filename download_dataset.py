"""
Simple script to download dataset using Kaggle Python API
Supports both environment variable (KAGGLE_API_TOKEN) and kaggle.json file
"""

import os
from pathlib import Path

try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    
    print("=" * 60)
    print("Downloading Chest X-Ray Pneumonia Dataset")
    print("=" * 60)
    
    # Initialize API
    api = KaggleApi()
    
    # Check for environment variables and configure API directly
    # Kaggle API expects KAGGLE_USERNAME and KAGGLE_KEY
    # User might have KAGGLE_API_TOKEN, so map it
    api_token = os.environ.get('KAGGLE_API_TOKEN') or os.environ.get('KAGGLE_KEY')
    api_username = os.environ.get('KAGGLE_USERNAME')
    
    if api_token:
        print("Detected API token in environment variable")
        # Manually configure the API with credentials
        if api_username:
            print(f"Using username: {api_username}")
            api.set_config_value('username', api_username)
        else:
            print("WARNING: KAGGLE_USERNAME not set.")
            print("The API may require your Kaggle username.")
            print("You can set it with: export KAGGLE_USERNAME=your_username")
            # Try to proceed anyway - some API versions might work with just the key
            api.set_config_value('username', 'kaggle')  # Placeholder
        
        api.set_config_value('key', api_token)
        print("Configured API with token from environment variable")
    else:
        print("No API token found in environment variables")
        print("Will try to use kaggle.json file if available")
    
    # Authenticate
    api.authenticate()
    
    # Download dataset
    dataset_name = "paultimothymooney/chest-xray-pneumonia"
    output_dir = "data"
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\nDownloading {dataset_name}...")
    print("This may take a few minutes...")
    
    api.dataset_download_files(dataset_name, path=output_dir, unzip=True)
    
    # Check if successful
    expected_path = Path(output_dir) / "chest_xray"
    if expected_path.exists():
        print(f"\n✓ Success! Dataset downloaded to: {expected_path.absolute()}")
    else:
        print(f"\n⚠ Dataset downloaded but structure may be different.")
        print(f"Check the {output_dir} directory for extracted files.")
        
except ImportError:
    print("ERROR: Kaggle package not installed")
    print("Install it using: pip install kaggle")
except Exception as e:
    print(f"\nERROR: {e}")
    print("\nTroubleshooting:")
    print("1. Make sure kaggle is installed: pip install kaggle")
    print("2. Set up API credentials using ONE of these methods:")
    print("\n   Method A - Environment Variable (Recommended):")
    print("   - Set KAGGLE_API_TOKEN environment variable:")
    print("     Windows: set KAGGLE_API_TOKEN=your_token_here")
    print("     Linux/Mac: export KAGGLE_API_TOKEN=your_token_here")
    print("\n   Method B - kaggle.json file:")
    print("   - Go to https://www.kaggle.com/settings")
    print("   - Click 'Create New API Token'")
    print("   - Save kaggle.json to: C:\\Users\\YourUsername\\.kaggle\\")
    print("\n3. Make sure you've accepted the dataset terms on Kaggle website")
    print("\nAlternatively, download manually from:")
    print("https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia")

