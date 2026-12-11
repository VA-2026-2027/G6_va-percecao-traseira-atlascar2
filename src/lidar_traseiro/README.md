# lidar_traseiro — Grupo 04 (perceção 3D traseira com o Velodyne VLP-16)

Pacote do **Grupo 04** (repositório `G04_LiDAR_Traseiro`), integrado no projeto do G6 para a parte 2.
Os nós são os deles, sem alterações: `segmentacao_solo_obst.py` (estrada, solo e obstáculos) e
`classificacao_objetos.py` (peões e veículos, em JSON). Para a integração:

- `launch/lidar.launch.py` remapeia `/percecao/*` para `/g04/*` (o nome genérico chocava com os
  outros grupos) e lê os parâmetros de `share/lidar_traseiro/config/params.yaml`;
- a TF do Velodyne vem do URDF comum (`src/va_g06/urdf/atlascar2.urdf.xacro`), com a pose
  calibrada pelo G04 e as malhas deles (`src/va_g06/urdf/meshes/`);
- `setup.py` instala os dois nós como executáveis (`ros2 run lidar_traseiro ...`).

O que o G6 usa: `/g04/classificacao` (distância e posição medidas, fusão com a câmara) e
`/g04/obstaculos` (assistente de estacionamento). Serviços: `velodyne`, `velodyne_nuvem` e `lidar`,
no perfil `lidar` do `compose.yaml`.
