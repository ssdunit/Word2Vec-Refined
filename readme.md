### How to Run
* **Go into the directory of the cloned repository**
* **Create a virtual environment and Install the required libraries**
```bash
python -m venv .venv
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip3 install requirements.txt
```
* **Go within the directory and activate the Venv**
```bash
cd src/
.venv/bin/activate
```
* **Run main.py**
```bash
python3 main.py
```
### HOW TO RUN IN COLAB SESSION
* **Go into the directory of the cloned repository**
  
* **Create the zip using the zipmaker.py**
```bash
python3 zip_maker.py
```

* **Download the zip file, Create a runtime session(Dont forget to switch to GPU) and upload the zip file**
  
* **Once it is uploaded in the code block paste the following**
```bash
!unzip src.zip
!python3 src/main.py
```

## Go watch a movie until it trains :)
