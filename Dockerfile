# Harvard Eye external evaluation kit
#   docker pull harrysuzc/harvard-eye-eval:1.0.2     (or: docker build -t harrysuzc/harvard-eye-eval:1.0.2 .)
FROM pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime

WORKDIR /opt/harvard-eye-eval
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY hee_eval ./hee_eval
COPY download_weights.py README.md ./
RUN chmod -R a+rX /opt/harvard-eye-eval

# no model weights and no data are in the image: mount them at run time
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/opt/harvard-eye-eval \
    HOME=/tmp HF_HOME=/tmp/hf TORCH_HOME=/tmp/torch XDG_CACHE_HOME=/tmp/.cache MPLCONFIGDIR=/tmp/mpl
ENTRYPOINT ["python"]
CMD ["-m", "hee_eval.run", "--help"]
