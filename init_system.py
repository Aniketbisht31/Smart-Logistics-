import subprocess
import os
import sys

def run_step(description, command):
    print(f"\n--- {description} ---")
    try:
        subprocess.run(command, shell=True, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error during {description}: {e}")
        sys.exit(1)

def main():
    # 1. Generate Data
    run_step("Generating Synthetic Data", "python utils/generate_data.py")
    
    # 2. Train Traffic Model
    run_step("Training Traffic Model", "python model/train.py --type traffic --epochs 3")
    
    # 3. Train Sales Model
    run_step("Training Sales Model", "python model/train.py --type sales --epochs 3")
    
    print("\n✅ Initialization complete!")
    print("You can now start the API with: uvicorn api.main:app --reload")

if __name__ == "__main__":
    main()
