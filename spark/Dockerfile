FROM apache/spark:3.5.7

USER root

WORKDIR /app

RUN pip install --no-cache-dir \
    pyspark==3.5.7 \
    jupyterlab \
    pandas \
    numpy \
    matplotlib \
    seaborn \
    plotly \
    pyarrow

ENV PYSPARK_PYTHON=python3

CMD ["bash", "-c", "jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --ServerApp.token=''"]