CONTAINER_NAME=lzc-pd-1225

docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

docker run -dit \
  --name "$CONTAINER_NAME" \
  --user=root \
  --shm-size=32g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
  -v /usr/local/Ascend/add-ons/:/usr/local/Ascend/add-ons/ \
  -v /var/log/npu/slog/:/var/log/npu/slog \
  -v /var/log/npu/profiling/:/var/log/npu/profiling \
  -v /var/log/npu/dump/:/var/log/npu/dump \
  -v /etc/hccn.conf:/etc/hccn.conf \
  -v /tmp:/tmp \
  -v /home:/home \
  -v /mnt:/mnt \
  -v /data:/data \
  -v /efs_rl:/efs_rl \
  -v /efs_data:/efs_data \
  --net=host \
  --ipc=host \
  --privileged \
  --device /dev/davinci0:/dev/davinci0 \
  --device /dev/davinci1:/dev/davinci1 \
  --device /dev/davinci2:/dev/davinci2 \
  --device /dev/davinci3:/dev/davinci3 \
  --device /dev/davinci4:/dev/davinci4 \
  --device /dev/davinci5:/dev/davinci5 \
  --device /dev/davinci6:/dev/davinci6 \
  --device /dev/davinci7:/dev/davinci7 \
  --device /dev/davinci8:/dev/davinci8 \
  --device /dev/davinci9:/dev/davinci9 \
  --device /dev/davinci10:/dev/davinci10 \
  --device /dev/davinci11:/dev/davinci11 \
  --device /dev/davinci12:/dev/davinci12 \
  --device /dev/davinci13:/dev/davinci13 \
  --device /dev/davinci14:/dev/davinci14 \
  --device /dev/davinci15:/dev/davinci15 \
  --device /dev/davinci_manager:/dev/davinci_manager \
  --device /dev/devmm_svm:/dev/devmm_svm \
  --device /dev/hisi_hdc:/dev/hisi_hdc \
  --runtime=runc \
  lzc-pd-pool:1225 \
  /bin/bash
