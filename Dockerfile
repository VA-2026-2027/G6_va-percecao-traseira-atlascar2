# Imagem do grupo G6 (ROS 2 Jazzy) — câmara traseira do ATLASCAR2. Parte 2: a mesma imagem corre
# também os sensores e os nós do G7 (GNSS/INS NovAtel, CAN, encoder, ESKF 3D) e do G04 (Velodyne VLP-16).
# Quando a imagem base dos docentes estiver publicada no repositório comum, basta trocar o BASE_IMAGE:
#   docker compose build --build-arg BASE_IMAGE=<imagem-base-do-repositorio-comum>
ARG BASE_IMAGE=ros:jazzy-ros-base
FROM ${BASE_IMAGE}

SHELL ["/bin/bash", "-c"]

# Tudo o que a app precisa é instalado aqui. Se não está no Dockerfile, não existe.
# Driver da câmara (usb_cam), compressão de imagem, gravação MCAP, URDF, visualização;
# G7: driver NovAtel, CAN (SocketCAN), encoder (série); G04: driver e nuvem do Velodyne.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-jazzy-usb-cam \
        ros-jazzy-novatel-oem7-driver \
        ros-jazzy-ros2-socketcan \
        ros-jazzy-can-msgs \
        ros-jazzy-ackermann-msgs \
        ros-jazzy-velodyne \
        ros-jazzy-sensor-msgs-py \
        iproute2 can-utils python3-serial python3-scipy \
        ros-jazzy-image-transport-plugins \
        ros-jazzy-rosbag2-storage-mcap \
        ros-jazzy-foxglove-bridge \
        ros-jazzy-rviz2 \
        ros-jazzy-xacro \
        ros-jazzy-robot-state-publisher \
        ros-jazzy-tf2-ros \
        ros-jazzy-vision-msgs \
        v4l-utils \
        python3-numpy \
        python3-pytest \
        python3-pip libgl1 libglib2.0-0 fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

# PyTorch: por omissão CUDA 12.8 (funciona também sem GPU, em CPU). Imagem mais pequena,
# só CPU (é o que o CI usa):  --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128
RUN pip3 install --no-cache-dir --break-system-packages torch torchvision --index-url ${TORCH_INDEX}

# TensorRT (opcional, ~4 GB, só com GPU NVIDIA): YOLO cerca de 3x mais rápido. TENSORRT=1 no .env antes
# do build; o modelo compila-se depois, uma vez, no próprio carro (ver percecao/acelerar.py).
# <11: as versões 11 precisam de mais um pacote (modelopt) para usar 16 bits.
ARG TENSORRT=0
RUN if [ "${TENSORRT}" = "1" ]; then \
        pip3 install --no-cache-dir --break-system-packages "tensorrt-cu12>=10.3,<11" onnx onnxslim "numpy<2"; fi

# Núcleo do processamento (pacote Python 'percecao' — o mesmo da aplicação off-line).
# numpy<2: as mensagens ROS 2 do Jazzy foram compiladas com numpy 1.x.
# OpenCV "headless" (sem janelas) e <4.12, a última compatível com numpy 1.x.
WORKDIR /ws/projeto
COPY pyproject.toml README.md ./
COPY percecao/ percecao/
COPY modelos/ modelos/
RUN pip3 install --no-cache-dir --break-system-packages . "numpy<2" \
 && pip3 uninstall -y --break-system-packages opencv-python \
 && pip3 install --no-cache-dir --break-system-packages "opencv-python-headless<4.12" "numpy<2"
# Pesos YOLO base dentro da imagem: no carro pode não haver internet
RUN cd modelos && python3 -c "from ultralytics import YOLO; YOLO('yolo11n.pt'); YOLO('yolo11m.pt')"
ENV VA_PROJETO=/ws/projeto

# Workspace ROS 2: o pacote comum (va_planeamento), os do grupo (va_g06, va_percecao_msgs) e os
# dos grupos parceiros da parte 2 (va_g07 do G7, lidar_traseiro do G04)
WORKDIR /ws
COPY src/ src/
RUN source /opt/ros/jazzy/setup.bash && colcon build

# Scripts dos sensores do G7 (driver NovAtel, CAN, encoder), com fim de linha LF garantido
COPY docker/g07/ /usr/local/bin/
RUN sed -i 's/\r$//' /usr/local/bin/*.sh /usr/local/bin/*.py \
    && chmod +x /usr/local/bin/*.sh /usr/local/bin/*.py

# Entrypoint: carrega o ROS 2 e o workspace antes de qualquer comando
RUN printf '%s\n' '#!/bin/bash' 'set -e' \
        'source /opt/ros/jazzy/setup.bash' 'source /ws/install/setup.bash' 'exec "$@"' \
        > /entrypoint.sh && chmod +x /entrypoint.sh \
    && echo 'source /ws/install/setup.bash' >> /root/.bashrc
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
