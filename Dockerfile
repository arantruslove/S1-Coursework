FROM python:3.11-slim

# Copying project files to the image
WORKDIR /s1
COPY . .

# Installing requirements
RUN pip install -r requirements.txt

# Installing s1_utilities as an editable package
RUN pip install -e .

# Start the Jupyter notebooks on port 8888
WORKDIR /s1
CMD ["jupyter", "notebook", "--port=8888", "--no-browser", "--ip=0.0.0.0", \
    "--allow-root", "--NotebookApp.token=''", "--notebook-dir=/s1/notebooks"]

