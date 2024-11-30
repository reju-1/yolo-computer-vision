# A Simple Object Detection System

## Clone the Repository
Clone the repository and navigate to it:
```bash
git clone <repo-url>
cd <repo>
```

## Environment Setup
1. Create a virtual environment:
   ```bash
   python -m venv .venv
   ```
2. Activate the virtual environment:
   ```bash
   source .venv/bin/activate
   ```
3. Install all dependencies:
   ```bash
   pip install -r requirements.txt
   ```

Your environment is now ready.

## Code Setup
1. Prepare your dataset in YOLO format.
2. Navigate to the `src` directory:
   ```bash
   cd src
   ```
3. Modify the `datasets.yaml` file:
   - Update the `path` attribute with the path to your dataset.
   - Ensure your dataset and the `datasets.yaml` file are in the same directory.

4. Train the model:
   ```bash
   python training_script.py
   ```
5. Test the performance:
   ```bash
   python testing_script.py
   ```

Now you're ready to train and test your object detection system!
