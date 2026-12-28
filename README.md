# Perceção visual traseira do ATLASCAR2

**Veículos Autónomos 2026/2027 · Grupo 06** — João Tomás (119137) · Tomás Frade (113507)

Perceção com a câmara traseira (Orbbec Astra Pro) do ATLASCAR2: deteção e seguimento de veículos,
duas rodas e peões; linhas da faixa, passadeiras e linhas de paragem; sinais de trânsito
portugueses; distância e tempo até à colisão; avisos de segurança; grelha de ocupação local atrás
do carro e planeamento local (A*) para avaliar a mudança de faixa. Em ROS 2 e Docker, com uma
aplicação para analisar as gravações fora de linha.

Na **parte 2** junta-se ao G7 (GNSS/INS, CAN e odometria: velocidade, posição e volante) e ao G04
(LiDAR Velodyne: distâncias medidas e obstáculos), com um assistente de estacionamento em
marcha-atrás, mudança de faixa com trajetórias candidatas, minimapa e mapa da volta
([Parte 2](#parte-2-integração-com-o-g7-e-o-g04)).

![Deteções na volta real com o ATLASCAR2](docs/img/demo.gif)

| | |
|---|---|
| **Sensor** | Orbbec Astra Pro (RGB-D), USB; cor 1280×720 a 15 fps (`usb_cam`), profundidade pelo driver Orbbec |
| **Posição no carro** | `camera_tras_link`, traseira, a olhar para trás: na volta de 21/12, x = −1,26 m, y = −0,63 m, z = 1,72 m em relação ao `base_link`, medida com `tools/calibrar_montagem.py` (valores no `.env`) |
| **Driver ROS 2** | `ros-jazzy-usb-cam` (cor); `OrbbecSDK_ROS2` (profundidade, `Dockerfile.rgbd`) |
| **Saídas** | `/g06/grelha_local`, `/g06/percecao/*`, `/g06/visualizacao/*`, `/g06/reacao/*`, `/g06/caminho_local`, `/g06/estado`, `/g06/trajetoria`, `/g06/candidatas` |
| **Parceiros (parte 2)** | G7: `/localizacao/eskf3d/odom`, `/localizacao/eskf3d`, `/can/steering_angle` · G04: `/g04/classificacao`, `/g04/obstaculos` |
| **Documentos** | [Plano de projeto](entrega/Plano_de_Projeto_G6.pdf) · [Relatório](entrega/Relatorio_G6.pdf) · [Apresentação](entrega/Apresentacao_G6.pdf) ([PPT](entrega/Apresentacao_G6.pptx)) |

**Conteúdo:** [Arquitetura](#arquitetura) · [Parte 2](#parte-2-integração-com-o-g7-e-o-g04) ·
[Como correr](#como-correr) · [Dados](#dados) ·
[Resultados](#resultados) · [Métodos](#métodos) · [Aplicação fora de linha](#aplicação-fora-de-linha) ·
[Estrutura do repositório](#estrutura-do-repositório) · [Limitações](#limitações-e-trabalho-futuro)

## Arquitetura

```
câmara (real | simulada | bag) --image_raw/compressed--> percecao --grelha_local--> local_astar (A*)
          + URDF (/tf_static)          |                    |  \--percecao/seguranca, agentes--> reacao
                                       |                    |
                                       +--> visualizador <--+  percecao/agentes, pavimento, seguranca
                                              \--> visualizacao/imagem_anotada, marcadores (RViz / Foxglove)
```

O **processamento está separado da visualização**: o nó `percecao` só processa e publica dados; o
nó `visualizador` subscreve a câmara e esses dados, junta as mensagens da mesma imagem pelo
carimbo de tempo e desenha (`va_g06/reconstrucao.py` converte as mensagens no formato do
desenho). O núcleo de processamento (`percecao/pipeline.py`) é o mesmo no ROS 2 e na aplicação
fora de linha.

| Serviço (compose) | Nós | Subscreve | Publica |
|---|---|---|---|
| `camera` (perfil `sensor`) | `usb_cam`, `robot_state_publisher` | — | `/atlascar2/camera_tras/image_raw/compressed`, `/atlascar2/camera_tras/camera_info`, `/tf_static` |
| `simulador` (perfil `simulado`) | `camara_simulada`, `robot_state_publisher` | — | os mesmos tópicos da câmara (vídeo de `data/` ou estrada sintética) |
| `reprodutor` (perfil `reproduzir`) | `ros2 bag play` | — | os tópicos do bag (`TOPICOS` no `.env`) |
| `percecao` | `percecao`, `visualizador`, `reacao` (`va_g06`) | imagem da câmara, `/tf_static`, G7 e G04 (parte 2), `/atlascar2/velocidade`, `/atlascar2/pisca`, `/atlascar2/marcha_atras` | tabela seguinte |
| `carro` (perfis `sensor`, `gnss`, `lidar`, `urdf`) | `robot_state_publisher` | — | `/tf_static` do URDF comum (parte 2) |
| `driver`, `can`, `encoder`, `localizacao` (perfil `gnss`) | do G7 | sensores | `/novatel/oem7/*`, `/can/*`, `/encoder/*`, `/localizacao/*`, TF `map → base_link` |
| `velodyne` (perfil `lidar`) | `velodyne_driver` | LiDAR (UDP) | `/velodyne_packets` |
| `velodyne_nuvem`, `lidar` (perfis `lidar`, `reproduzir`) | `velodyne_pointcloud`, G04 | `/velodyne_packets` | `/velodyne_points`, `/g04/*` |
| `planeador` | `local_astar` (`va_planeamento`, comum) | `/g06/grelha_local` | `/g06/caminho_local`, `/g06/estado`, `/g06/zona_proibida` |

### Tópicos

| Tópico | Tipo | frame_id | Conteúdo |
|---|---|---|---|
| `/atlascar2/camera_tras/image_raw/compressed` | sensor_msgs/CompressedImage | `camera_tras_optical_frame` | imagem da câmara, 15 Hz (é a que se grava) |
| `/g06/grelha_local` | nav_msgs/OccupancyGrid | `base_link` | grelha de ocupação atrás do carro |
| `/g06/percecao/agentes` | va_percecao_msgs/Agentes | `camera_tras_optical_frame` | veículos, duas rodas, peões e sinais: ID, distância, faixa (lado do carro), TTC, velocidade de aproximação, movimento (`parado`, `segue`, `contrario`) |
| `/g06/percecao/deteccoes` | vision_msgs/Detection2DArray | idem | as mesmas caixas em tipos normalizados |
| `/g06/percecao/pavimento` | va_percecao_msgs/Pavimento | idem | linhas da faixa e tipo (com os traços reais das tracejadas), divisória estimada, passadeiras, guias de abrandamento, linhas de paragem |
| `/g06/percecao/seguranca` | va_percecao_msgs/EstadoSeguranca | idem | veículo atrás (distância, distância mínima, TTC), mudança de faixa, espaço livre, marcha-atrás (TTC ao obstáculo), velocidade do carro usada e de onde veio, avisos |
| `/g06/visualizacao/imagem_anotada/compressed` | sensor_msgs/CompressedImage | idem | imagem com o painel, caixas, faixa e vista de topo (só se alguém subscrever) |
| `/g06/visualizacao/marcadores` | visualization_msgs/MarkerArray | `camera_tras_link` | agentes em 3D |
| `/g06/reacao/acao` | va_percecao_msgs/Acao | idem | nível e comandos (`LIGAR_QUATRO_PISCAS`, `NAO_MUDAR_ESQUERDA`, `PARAR_MARCHA_ATRAS`, …) |
| `/g06/reacao/aviso` | std_msgs/String | — | texto para o condutor (quando muda) |

O driver publica com QoS *best effort* e a perceção subscreve com o mesmo perfil. A perceção trata
sempre a imagem **mais recente**: se o modelo for mais lento do que a câmara, salta imagens em vez
de acumular atraso.

### Grelha local

`/g06/grelha_local`, no `base_link`, com o `header.stamp` da imagem que lhe deu origem; 0,2 m por
célula, x de −35 a 5 m (a câmara vê para trás), y de −10 a 10 m.

| Valor | Significado |
|---|---|
| **100** ocupado | veículos, duas rodas e peões como caixas no chão (pelo modelo monocular de chão plano); linhas contínuas |
| **0** livre | chão visível dentro do campo de visão (66°), até ao primeiro obstáculo ou 30 m; o próprio carro e os 3 m atrás dele |
| **−1** desconhecido | escondido atrás de um veículo, fora do campo de visão ou demasiado longe |

A pose da câmara vem do `/tf_static` (URDF); sem TF usa-se o parâmetro `pose_camara_omissao`.

**Mudança de faixa.** O objetivo do planeador comum é a faixa ao lado, 20 m atrás do carro
(`objetivo_x: -20`, `objetivo_y: 3.5` para a esquerda; −3,5 para a direita), num corredor limitado
à estrada (|y| ≤ 5,25 m). O que a câmara não vê não conta como livre (`desconhecido_livre: false`).
Se o caminho chega à faixa pedida, a mudança é possível; se não chega ou o estado é `BLOQUEADO`, é
insegura. A perceção publica também a decisão direta em `/g06/percecao/seguranca`
(`mudar_esquerda` / `mudar_direita`: livre, ocupado, proibido por linha contínua ou incerto).

## Parte 2: integração com o G7 e o G04

A câmara junta-se a dois grupos parceiros, que correm na mesma imagem Docker e no mesmo compose:

| Grupo | Sensores | Pacote | Tópicos usados pelo G6 | Para quê |
|---|---|---|---|---|
| **G7** | GNSS/INS NovAtel SPAN-IGM, CAN do carro, encoder da roda | `src/va_g07` | `/localizacao/eskf3d/odom` (nav_msgs/Odometry), `/localizacao/eskf3d` (sensor_msgs/NavSatFix), `/can/steering_angle` (ackermann_msgs/AckermannDriveStamped), TF `map → base_link` | velocidade do carro com sinal, posição e rumo, ângulo das rodas |
| **G04** | LiDAR Velodyne VLP-16 traseiro | `src/lidar_traseiro` | `/g04/classificacao` (std_msgs/String, JSON), `/g04/obstaculos` (sensor_msgs/PointCloud2), no `base_footprint` | posição medida de peões e veículos; obstáculos (muros, pilaretes, arbustos) |

O código dos dois grupos entrou como estava, com três alterações para a integração:
- **G7:** o ESKF 3D publica também a TF `map → base_link` (parâmetro `publicar_tf`, ligado no
  compose); os scripts dos sensores estão em `docker/g07/`; um teste mudou de nome
  (`test_astar_g07.py`) para não chocar com o do planeador comum.
- **G04:** os tópicos `/percecao/*` passam a `/g04/*` por remapeamento (`lidar.launch.py`), para não
  chocarem com os dos outros grupos; a pose do Velodyne vem do URDF comum, em vez de uma TF
  identidade; um peão não pode ter o topo acima de 2,2 m (parâmetro `peao_z_topo_max`, ver o
  [teste com o bag do G04](#teste-com-o-bag-do-lidar-do-g04-19112026)).

```
Astra Pro ---imagem------------------------------------------> percecao (G6) --> agentes, seguranca,
NovAtel + CAN + encoder --> localizacao (G7, ESKF 3D) --odom, NavSatFix-->  |     estacionamento,
                        \---------------- /can/steering_angle ------------->|     manobras, trajetoria,
VLP-16 --/velodyne_packets--> velodyne_nuvem --/velodyne_points--> lidar (G04)    grelha_local
                                      /g04/classificacao, obstaculos ----------->+
carro (URDF comum) --/tf_static: base_footprint, camera_tras, velodyne, imu_link, gps
localizacao --/tf: map -> base_link
```

O **URDF comum** (`src/va_g06/urdf/atlascar2.urdf.xacro`, serviço `carro`) tem a raiz no
`base_link` do G7 (centro das 4 rodas, 0,305 m acima do chão), o `base_footprint` no chão (o
referencial do G04), o Velodyne e a câmara com as poses do `.env`, a IMU e a antena do G7 e o modelo 3D do carro do G04 (para o RViz e o Foxglove).

### Câmara e LiDAR: o que substitui e o que confirma

| Grandeza | Fonte | Porquê |
|---|---|---|
| Distância até 18 m (a zona do G04) | **LiDAR**, substitui a da câmara | é medida; a monocular erra mais com a distância, em subidas e descidas e com a caixa cortada |
| Distância para lá dos 18 m | câmara | o G04 só classifica até aí |
| TTC | **distância do LiDAR** a dividir pela velocidade de aproximação (declive robusto da distância nos últimos 2 s, a partir de 0,5 s de seguimento); o crescimento da caixa só confirma | a distância dá o sinal e a escala; o crescimento depende da estabilidade da caixa |
| Classe | **câmara** | o YOLO distingue carro, camião, mota, bicicleta e peão; o LiDAR só peão ou veículo, pelas dimensões |
| Objeto que só o LiDAR vê | entra como obstáculo (`lidar_veic`, `lidar_peao`), com seguimento próprio (ID, velocidade, TTC) | fora dos 66° da câmara, contraluz, noite |
| "Peão" do LiDAR que a câmara devia ver e não vê | passa a obstáculo ao fim de 8 imagens (~0,5 s): sem avisos de peão, mas o estacionamento conta com ele pela nuvem. Só com a imagem clara (nível médio ≥ 40) | o G04 classifica pelas dimensões e postes ou pilaretes passam por peões; de noite o YOLO falha pessoas |
| Objeto da câmara que o G04 não classificou, mas onde há pontos do LiDAR | distância do **LiDAR**, pelo grupo de pontos dentro da caixa que bate com a distância da câmara | o G04 junta ou rejeita pelas dimensões os carros estacionados em fila |
| Objeto que só a câmara vê, dentro da zona do LiDAR | fica, com menos confiança: o perigo precisa de 5 confirmações seguidas em vez de 3 | pode ser um falso positivo da câmara |

A associação (`percecao/fusao_lidar.py`) projeta as caixas do LiDAR na imagem, compensa o
movimento do carro entre os dois instantes e emparelha por sobreposição horizontal e diferença de
distância. Cada agente publicado diz de onde vem a distância (`fonte_distancia`: `camara` ou
`lidar`) e se o LiDAR o confirma (`confirmado_lidar`).

### Velocidade, posição e percurso (G7)

- A velocidade do ESKF 3D substitui a estimada pela câmara, que fica de reserva se o G7 se calar
  mais de 1 s. A marcha-atrás sai do sinal da velocidade.
- **Sem o encoder o ESKF não publica nada.** Nesse caso usam-se diretamente a NovAtel
  (`/novatel/oem7/inspva`, `inspvax`, `bestvel` e `fix`): o rumo do INS só depois de alinhado
  (desvio ≤ 3°) e a posição só com desvio ≤ 5 m (INS) ou ≤ 8 m (GNSS). Antes disso, a velocidade é a da
  câmara.
- **Relógio da câmara** (`percecao/sincronizacao.py`): a imagem chega 0,21 s depois de tirada e o
  carimbo do `usb_cam` pode estar errado (1,2 s na volta de 21/12). O nó corrige-o pelos instantes de
  chegada; sem isso as imagens nunca seriam associadas às nuvens certas.
- **Minimapa** no canto da imagem anotada: o percurso com o norte para cima (janela de 160 m), o
  rumo do carro, os avisos no sítio onde aconteceram e a distância percorrida.
- **Mapa da volta** (`mapa_volta.html`, sobre o OpenStreetMap, e `mapa_volta.png`): fica em
  `data/mapa_<data>_<hora>/` ao parar o compose e em `resultados/` na aplicação fora de linha. A aplicação
  mostra-o no fim: na página de resultados (clicar abre o interativo), no player quando o vídeo acaba
  (ou com a tecla M) e nos últimos 6 s do vídeo anotado.

Na sessão de 26/11 do G7 (19,8 min, 5,34 km; uma volta do G7, não a da câmara do G6), o percurso
do ESKF 3D segue a estrada também no parque subterrâneo, sem GNSS; com a posição da NovAtel
(INSPVA) o mesmo troço dá um salto de quase 300 m.

![Mapa da volta, a partir da gravação do G7](docs/img/mapa_volta_g7.png)

### Estacionamento em marcha-atrás

`percecao/estacionamento.py`, como os sensores de estacionamento dos carros de série:
- **liga-se sozinho** quando o carro recua (velocidade < −0,15 m/s durante 0,3 s, ou
  `/atlascar2/marcha_atras`) e desliga-se ao seguir para a frente (sem o sinal da marcha: mais de
  3 m ou acima de 2 m/s) ou 15 s depois de deixar de recuar;
- **três setores** (esquerda, centro e direita do carro): verde a menos de 3 m, amarelo a menos de
  1,5 m e vermelho a menos de 0,6 m do para-choques, com um bip cada vez mais rápido, contínuo no
  vermelho;
- **linhas-guia que curvam com o volante**: o ângulo das rodas vem do CAN do G7; sem CAN, do que
  explica a rotação do carro (rumo do INS ou, sem ele, a vista pela câmara). Estão coloridas pela distância e dão a distância até tocar ao
  longo do trajeto previsto;
- **obstáculos** da câmara (a face mais próxima de cada objeto no chão: um carro estacionado ao
  lado não entra no caminho) e da nuvem de obstáculos do G04 (entre 0,15 e 2 m de altura: abaixo são
  restos de chão, acima são ramos e tetos; pontos soltos, com menos de 5 vizinhos a 0,3 m, não contam), guardados num referencial fixo ao chão. O que sai da imagem por baixo
  ou do campo do LiDAR continua a contar pela odometria (`~` no cartão). Cada ponto do LiDAR guarda a
  sua altura: um objeto alto que deixa de ser visto onde o LiDAR o veria sai da memória; um baixo
  que entrou na zona cega fica.

A reação usa o nível do assistente (vermelho → `PARAR_MARCHA_ATRAS`, amarelo →
`ABRANDAR_MARCHA_ATRAS`) e o painel mostra o mesmo espaço livre. Enquanto está ligado, as
etiquetas dos objetos deixam de mostrar a distância e o TTC de condução, e saem os avisos de
"veículo atrás" e de ângulo morto: medem outra coisa e contradiziam a folga do cartão.

Na volta 5 (só a câmara: sem CAN nem LiDAR), as duas manobras:
- **Junto a uma carrinha (358–388 s):** verde a partir dos 371 s (2,7 m), amarelo aos 375 s, vermelho
  (PARE) dos 377 aos 384 s, ao passar junto à esquina da carrinha; o condutor parou aos ~386 s.
  Nos últimos metros a carrinha já está abaixo da imagem e a distância vem da memória (`~`).
- **Entre carros estacionados (936–976 s):** os carros parados ao lado não dão alarme; PARE aos
  953–957 s, ao passar junto de um carro preto em diagonal; no resto, livre ou verde.

![Assistente de estacionamento na volta 5 (376 s, amarelo a 1,0 m; matrícula desfocada)](docs/img/estacionamento.jpg)

### Teste com o bag do LiDAR do G04 (19/11/2026)

O G04 gravou 12 minutos do VLP-16 num parque (`g00_velodyne_20261119_113314_teste`: só
`/velodyne_points`, `/velodyne_packets` e um `/tf_static`). O bag não tem câmara, odometria nem os
tópicos `/g04/*`. `percecao/lidar_g04.py` corre o processamento do G04 sem ROS, com as funções
deles tal como estão em `src/lidar_traseiro`. Faz os mesmos passos dos nós: a nuvem (ou os pacotes),
a pose do URDF comum e o `params.yaml`. O `/tf_static` do bag tem uma pose provisória do Velodyne
(0; 0; 1,6 m, sem rotação), que o `run.sh` do G04 também não usa. `tools/lidar_g04_offline.py`
guarda os resultados para análise:

```bash
python tools/lidar_g04_offline.py data/bags_ros2/g00_velodyne_20261119_113314_teste --saida resultados/lidar_g04
```

Resultados nas 14 432 nuvens (728 s):
- **Pose do LiDAR:** o chão ajustado pelo G04 fica a z = 0,03 m (mediana; 5–95 %: −0,03 a 0,09 m)
  no `base_footprint`, o que confirma a pose calibrada. O ajuste nunca falhou.
- **Tempo:** 8,5 ms por nuvem (p95 14 ms) neste PC, com a segmentação e a classificação juntas.
- **Objetos:** 2,2 por nuvem (0,6 peões e 1,6 veículos). Os veículos são sobretudo as filas de carros
  estacionados. O G04 classifica só pelas dimensões, e 28 % dos "peões" tinham o topo acima de
  2,2 m (até 2,8 m), o que nenhuma pessoa tem. Eram postes, sinais e troncos com a base cortada pela
  remoção do solo, que fica com a altura de uma pessoa. Com o limite `peao_z_topo_max: 2.2`
  saíram esses 3 204 (de 11 312) e não mudou mais nenhum objeto. Continuam nos obstáculos, para o
  estacionamento.
- **Dados em duplicado:** cada nuvem cobre uma volta completa (0,1 s, 76 pacotes), mas há duas por
  cada 0,1 s, com 36 a 40 dos 76 pacotes em comum: na gravação corriam dois drivers. E o bag guarda
  a nuvem (9,3 GB) e os pacotes de onde ela sai (1,3 GB). O `compose.yaml` deste projeto arranca um
  só driver, a 600 rpm, e passou a gravar só os pacotes (ver [abaixo](#correr-com-os-três-grupos)).
- **Pacotes sem ROS:** `percecao/velodyne.py` converte os pacotes em nuvem com as contas do
  `velodyne_pointcloud` (calibração de fábrica do VLP-16). Comparado com as nuvens do driver no
  mesmo bag: os mesmos pontos, pela mesma ordem e com o mesmo anel, a menos de 0,03 mm. O G04 dá
  sobre eles os mesmos objetos em 99,8–100 % dos casos (a mesma classe, a menos de 4 cm); o resto
  são objetos no limite, que o RANSAC do solo decide de outra forma com diferenças de 0,03 mm.
- **Zona cega atrás:** o VLP-16 só olha até 15° para baixo e o chão só aparece a ~2,2 m do
  para-choques (3,9–4,2 m do `base_link` atrás do carro; mais para os lados). A pose do URDF
  prevê o mesmo. Um obstáculo baixo mais perto do que isto não é visto. Um alto vê-se: a 1 m do
  para-choques, a partir de ~0,8 m de altura.

![Nuvem do G04 vista de cima, com os objetos classificados (a cinzento claro o chão, a escuro os obstáculos)](docs/img/lidar_g04.png)

A seguir, as saídas do G04 passaram pelo código da parte 2: leitura do JSON, seguimento dos
objetos que só o LiDAR vê, segurança e estacionamento. A velocidade do carro foi estimada só
para este teste, alinhando nuvens seguidas (ICP 2D), no lugar da do G7. O carro anda devagar no
parque (2–4 m/s), pára e recua duas vezes (166–171 s e 178–184 s, ~6 m).
- **Objetos parados com o carro parado:** a velocidade de aproximação medida fica entre −0,3 e
  +0,3 m/s (5–95 %), sem falsos "a aproximar-se".
- **Corrigido no estacionamento:** o assistente achava que o LiDAR via o chão a partir de 0,3 m do
  para-choques. Um obstáculo baixo que entrava na zona cega era apagado da memória como se tivesse
  desaparecido. Agora a zona que o LiDAR vê sai da pose e do campo vertical do VLP-16, à altura de
  cada ponto.
- **Também corrigido:**
  - o assistente ficava ligado a seguir em frente a ~1 m/s depois da marcha-atrás (dava vermelho aos
    185–190 s); agora desliga após 3 m;
  - um ponto acima de 2 m deu um falso vermelho aos 185 s;
  - uma nuvem vazia não apagava os pontos antigos do LiDAR.
- **Avisos:** os de perigo são "peões" do G04 no corredor atrás do carro (7 episódios, por exemplo
  aos 705–727 s, um a 3 m com 1,7 m de altura) e um carro que passou a 2–3 m atrás aos 679 s
  (TTC 0,9 s). O limite dos postes não mudou nenhum: são objetos com a altura de uma pessoa, e
  sem câmara não dá para saber quais o são. Com a câmara, um "peão" que o YOLO não vê passa a
  obstáculo (ver [Câmara e LiDAR](#câmara-e-lidar-o-que-substitui-e-o-que-confirma)).

### Volta com os três sensores (21/12/2026)

11 minutos pela cidade e pelo campus com a câmara, o Velodyne e a NovAtel no mesmo bag, com uma manobra de
estacionamento (512–540 s). Processada fora de linha, imagem a imagem, com o YOLO11m a 1280 px.

| | Antes | Agora |
|---|---|---|
| Erro mediano da distância da câmara (contra o LiDAR, carros inteiros) | 24 % | 11 % |
| Velocidade estimada pela câmara / velocidade do INS | 0,91 | 0,98 |
| Avisos de ângulo morto (sem o troço 225–440 s) | 95 s | 0,4 s |
| Avisos de veículo atrás (sem o troço 225–440 s) | 27 s | 0 s |

"Antes": nas distâncias, a posição da câmara usada até então (x −0,50, y 0, z 1,45 m, sem rotação); no
resto, uma primeira estimativa da rotação, com a mesma navegação e sem as correções abaixo.
- **O que mudou:** a pose medida da câmara e do Velodyne, a caixa do YOLO em vez da do seguidor, a distância
  pelos pontos do LiDAR dentro da caixa e os avisos só com quem acompanha ou se aproxima. Os avisos
  retirados eram carros estacionados; os 17 que ficam, vistos um a um numa imagem a meio, são reais.
- **Seguidor:** o carro que veio atrás entre os 260 e os 403 s é seguido, também parado nos semáforos.
- **Estacionamento:** o assistente ligou-se nas três marchas-atrás (saída do edifício, inversão aos 430 s e
  lugar aos 512 s) e só aí. No lugar, restos de chão davam um falso "obstáculo a 0,9 m"; já não dão.
- **Passadeiras, guias de abrandamento e linhas de paragem**, vistas uma a uma em toda a volta (as que duram mais
  de 3 imagens; a mesma passadeira pode contar mais de uma vez): as 48 deteções de passadeira são reais, incluindo
  as das lombas a contraluz (83, 100 e 113 s) e as meio apagadas pelo reflexo (53, 419 e 609 s); das 25 de linhas
  de paragem, 24 são reais e uma é duvidosa (441 s). As guias dos 322 s estão certas; um lancil passa por guias
  durante 4 imagens (65 s).
- **Sinais**, em 83 passagens anotadas à mão: 37 com o nome certo, 14 errado e 32 só com a categoria
  (antes 37, 34 e 12).
- **O que ainda falha:** as linhas de paragem ao lado das passadeiras apagadas pelo reflexo (53, 419 e 609 s) não
  são detetadas, e uma junta do asfalto passa por linha da faixa (463 s).
- **O que faltou na gravação:** `/encoder/*` e `/can/*` sem mensagens (logo, sem ESKF nem volante), o LiDAR parou
  86 s (72–157 s) e a perceção não arrancou, por um argumento vazio no `compose.yaml`, já corrigido. A posição só
  existe a partir dos 52 s: o percurso começou dentro de um edifício.

### Mudança de faixa com trajetórias candidatas (Frenet)

`percecao/manobras.py`, como no guia da parte 2:
- **estrada:** a rota do G7 à volta do carro (CSV lat,lon em `ROTA`, no `.env`); sem rota, uma
  reta pelo centro da faixa vista atrás; sem rota nem linhas (parques, ruas sem marcas) não há
  faixas para mudar e fica a regra simples da parte 1;
- **candidatas:** ficar, esquerda e direita, com perfil lateral quíntico (sem saltos de velocidade
  nem de aceleração lateral), em 3, 4 e 5 s;
- **invalidação:** os veículos e duas rodas de trás (câmara e LiDAR), previstos a velocidade
  constante. Uma candidata é inválida se se cruza com um deles, se deixa menos de 1 s a quem vem na
  faixa de destino, ou se atravessa uma linha contínua;
- **escolha:** a válida com menor aceleração lateral; com o pisca, a do lado pedido (se não der, ficar);
- **sem piscar:** um lado fecha logo, mas só volta a livre ao fim de 0,7 s seguidos sem ninguém: um veículo que
  falha numa ou duas imagens não abre a faixa a quem vai mudar;
- **há mesmo faixa?** não vir ninguém não chega, porque ao lado pode só haver o passeio. Um lado só é *livre* se a
  câmara lá viu uma linha tracejada branca durante 2 s, nos últimos 5 s; senão fica *incerto*. As linhas amarelas
  junto ao passeio não contam, e com veículos parados nesse lado fica *ocupado*, também nos intervalos da fila.

O estado `mudar_esquerda`/`mudar_direita` de `/g06/percecao/seguranca` passa a vir das
candidatas; `/g06/trajetoria` tem a escolhida e `/g06/candidatas` todas, para o RViz.

Na volta 5 (só a câmara, sem rota nem velocidade verdadeira) as linhas da faixa só se veem em
dois troços de estrada:
- **395–465 s:** as candidatas estiveram ativas 21 s (no resto o carro estava parado, em
  marcha-atrás ou sem linhas). Esquerda: proibida pela linha contínua 58 % do tempo, livre 36 %,
  ocupada 6 %. Direita: livre 80 %, ocupada 20 %, pelos carros estacionados ao nosso lado. Sem
  pisca, a escolhida foi sempre ficar na faixa.
- **255–345 s:** é o troço mais rápido e a câmara só estimou a velocidade em 4 % das imagens,
  por isso as candidatas quase não correram. É o que a velocidade do G7 resolve.

A volta 5 é urbana e quase sem ultrapassagens, por isso serve para verificar que não há avisos
falsos, não para medir mudanças de faixa reais.

**Validação na volta de 21/12** (`g06_atlascar2_20261221_112741_percurso1`, câmara do G6 + LiDAR do G04 + velocidade
da NovAtel do G7), com candidatas em 5913 das 9894 imagens:

| | |
|---|---|
| Ciclos com pelo menos uma candidata válida | 100 % (ficar na faixa nunca é invalidado) |
| Ciclos com candidatas invalidadas por: | faixa não vista 56 %, veículo da câmara (G6) 47 %, linha contínua 23 %, LiDAR (G04) 16 %, parados ao lado 13 % |
| Esquerda | livre 21 %, ocupado 38 %, proibido 19 %, incerto 21 % |
| Direita | livre 1 %, ocupado 46 %, proibido 9 %, incerto 44 % |
| Largura da faixa medida pela câmara | 3,39 m (mediana de 333 imagens com as duas linhas; os 3,5 m só servem até haver medida) |

![Candidatas em quatro instantes: a verde a escolhida, a cinzento as válidas, a vermelho as inválidas](docs/img/manobras.jpg)

- **De onde vem a estrada:** das linhas que a câmara vê, porque não havia rota gravada. A do GNSS teria um erro
  grande demais para escolher a faixa: na volta nunca houve RTK, e o desvio-padrão dado pelo recetor foi de
  0,4 m (latitude) e 0,3 m (longitude) em mediana, mas de 12 a 15 m entre os 40 e os 80 s, à saída do edifício.
- **Certo**, visto nas imagens: a fila estacionada à direita (2:05), a segunda faixa da rotunda (4:19), o passeio que
  fica *incerto* em vez de livre (6:13) e a linha contínua (8:07). Dos 23 períodos em que a esquerda
  ficou *livre*, vistos um a um, havia sempre estrada desse lado.
- **Errado:** a direita esteve *livre* 5,5 s, dos quais 1,6 s aos 215–219 s por causa de uma linha gasta a
  1,5 m do lancil, onde não cabe uma faixa. O LiDAR toma por veículo a decoração da rotunda (4:17) e as grades (8:07):
  dá *ocupado* sem lá haver carro, um erro para o lado seguro.
- **Não se vê para a frente:** com um sentido para cada lado, *esquerda livre* diz que há faixa e que ninguém vem de
  trás; quem vem em sentido contrário não aparece numa câmara traseira.
- **Falta:** a volta não tem mudanças de faixa feitas de propósito nem pisca gravado, por isso a escolhida foi sempre
  ficar. A decisão de cada lado está validada; a manobra completa ainda não.

### Tópicos novos

| Tópico | Tipo | frame_id | Conteúdo |
|---|---|---|---|
| `/g06/percecao/estacionamento` | va_percecao_msgs/Estacionamento | `base_link` | ativo, nível, distância mínima e até tocar, setores, bip, ângulo das rodas usado, trajeto previsto, obstáculos em memória |
| `/g06/percecao/manobras` | va_percecao_msgs/Manobras | `base_link` | candidatas (lado, duração, válida, motivo, custo, pontos) e a escolhida |
| `/g06/trajetoria` | nav_msgs/Path | `base_link` | a candidata escolhida |
| `/g06/candidatas` | visualization_msgs/MarkerArray | `base_link` | as candidatas: verde a escolhida, branco as válidas, vermelho as inválidas |

### Correr com os três grupos

```bash
# no carro, antes de sair: estão todos os sensores a enviar? (esperar por "TUDO OK"; Ctrl+C para sair)
docker compose --profile sensor --profile gnss --profile lidar --profile verificar up
# câmara + GNSS, CAN e encoder + LiDAR, tudo num só bag em data/
docker compose --profile sensor --profile gnss --profile lidar --profile gravar up
# logo a seguir à volta: o bag ficou completo?
python tools/verificar_gravacao.py data/g06_atlascar2_<data>_<hora>_<percurso>
# depois, a partir do bag (a perceção do G6 refaz-se; o G7 e o G04 vêm do bag)
BAG=g06_atlascar2_<data>_<hora>_<percurso> docker compose --profile reproduzir up
```

- O gravador guarda a câmara, `/novatel/oem7/*`, `/can/*`, `/encoder/*`, `/localizacao/*`,
  `/g06/*` (sem a imagem anotada) e as TF. Do LiDAR guarda só os pacotes do sensor
  (`/velodyne_packets`, ~3 GB por hora): a nuvem (~23 GB por hora) e os `/g04/*` refazem-se deles.
  Ao reproduzir, o `velodyne_nuvem` e o G04 arrancam com o perfil `reproduzir`.
- **Vigia dos sensores** (serviço `sensores`, com os perfis `verificar` e `gravar`): escreve no terminal
  quando um sensor não envia nada, se cala ou vem devagar demais, com o que verificar, e quando volta; de
  5 em 5 s, uma linha com todos. Publica o mesmo em `/g06/sensores/aviso` e `/g06/sensores/estado`, que ficam
  no bag. Os esperados estão em `SENSORES`, no `.env`: tirar os que não vão ligados. No bag de
  21/12, `tools/verificar_gravacao.py` aponta em 4 s o CAN, o encoder e a perceção sem mensagens e o LiDAR
  parado dos 72 aos 157 s. O limite do encoder (30 s) e o do CAN são provisórios, por falta de gravação.
- A ligação aos sensores está no `.env`: `OEM7_*` (recetor), `CAN_*` (CAN e ângulo de direção,
  calibrados pelo G7), `ENCODER_*`, `VELODYNE_IP` e `ROTA`.
- **Encoder e CAN arrancam sempre com o GNSS** (perfil `gnss`) e procuram-se sozinhos, também com adaptadores
  USB pelo meio. O encoder é a porta série que escreve `position = N` (a do recetor, `OEM7_DEVICE`, nunca é
  lida); o CAN é a `can0` ou, se não existir, a primeira interface CAN. Se faltar algum,
  `docker compose logs encoder can` diz porquê: cabo, módulo do Ubuntu (`sudo modprobe usb_8dev`), ignição ou baud.
  Com tudo a correr, `docker compose exec driver verificar.sh` mostra as portas e se há mensagens.
- Num bag só com os sensores do G7 (sem `/localizacao/*`), o ESKF corre ao lado:
  `docker compose up localizacao` noutro terminal. No bag do G04 (só o LiDAR, com uma pose
  provisória no `/tf_static`): `TOPICOS=/velodyne_packets` no `.env` e `docker compose up carro`
  noutro terminal, para a pose do URDF comum.
- A aplicação fora de linha (`python -m percecao`, sem ROS) também lê do bag a navegação do G7,
  a marcha-atrás e o pisca. Do LiDAR usa os `/g04/*`, se o bag os tiver; senão corre o G04 sobre
  os pacotes (ou a nuvem) com `percecao/lidar_g04.py`, uma vez, e guarda o resultado ao lado da
  cache do vídeo.

## Como correr

Requisitos: Docker (Ubuntu 24.04 com Docker Engine, ou Windows com Docker Desktop, sem sensores) e
Git LFS (modelos treinados).

```bash
git clone https://github.com/VA-2026-2027/G6_va-percecao-traseira-atlascar2
cd G6_va-percecao-traseira-atlascar2
git lfs pull --include="modelos/*"
docker compose build
docker compose --profile simulado up                        # sem câmara: câmara simulada
docker compose --profile sensor up                          # com a câmara ligada (Linux)
BAG=<pasta_em_data> docker compose --profile reproduzir up  # com um bag gravado
```

- **Visualização:** `--profile foxglove` e, no Foxglove/Lichtblick, `ws://localhost:8765` (painel 3D
  com *Display frame* `base_link`: `/g06/grelha_local`, `/g06/caminho_local`,
  `/g06/visualizacao/marcadores`; painel Image: `/g06/visualizacao/imagem_anotada/compressed`).
  Em Linux também `--profile rviz`.
- **Gravar** os sensores ligados e os resultados num só bag em `data/`: juntar `--profile gravar`
  (fica em `data/g06_atlascar2_<data>_<hora>_<PERCURSO>/`).
- **Outro tópico de imagem** (por exemplo num bag de outro sistema): `IMAGE_TOPIC` no `.env` e,
  para `sensor_msgs/Image` sem compressão, `COMPRIMIDA=false`; vale para a perceção, a
  visualização e o `--profile reproduzir`, sem reconstruir a imagem.
- **Câmara simulada com um vídeo:** `VIDEO_SIM=/data/<vídeo>.mp4` no `.env`; para um vídeo lado a
  lado (cor | profundidade) também `METADE_SIM=esquerda`.
- **GPU NVIDIA:** `docker compose -f compose.yaml -f compose.gpu.yaml ...`; sem GPU, no `.env`,
  `MODELO=modelos/yolo11n.pt` e `IMGSZ=640`.
- **YOLO em TensorRT** (opcional, só GPU NVIDIA; ganho em [Escolha do modelo](#escolha-do-modelo)): pôr
  `TENSORRT=1` no `.env`, construir a imagem e compilar o modelo, uma vez em cada computador:

  ```bash
  docker compose build
  docker compose -f compose.yaml -f compose.gpu.yaml run --rm percecao \
    python3 -m percecao.acelerar /ws/projeto/modelos/yolo11m.pt --saida /data/tensorrt
  ```

  Depois, no `.env`, `MODELO=/data/tensorrt/yolo11m.engine` e `IMGSZ=1280`. Se o ficheiro não servir (outra
  placa, outro tamanho de imagem), o nó avisa e usa o `.pt`.
- **Windows** (PowerShell): `$env:COMPOSE_FILE = "compose.windows.yaml"` antes dos comandos.
- **Valores ao vivo:** `docker compose exec percecao bash` e `ros2 topic echo /g06/percecao/seguranca`.
- **Desenvolvimento:** VS Code com *Dev Containers* (`.devcontainer/`), `colcon build --symlink-install`.

**Parâmetros que dependem do carro** (`.env` e `src/va_g06/config/`):
- `video_device` e `pixel_format` em `usb_cam.yaml` (`v4l2-ctl --list-devices`; sem imagem,
  `pixel_format: yuyv` com 640×480);
- pose da câmara `CAM_X … CAM_YAW` e do Velodyne `VELO_X … VELO_YAW` no `.env`. **Mudam sempre que
  os sensores se desmontam**: gravar uma volta com os três sensores e correr
  `python tools/calibrar_montagem.py data/bags_ros2/<bag>`, que as mede em ~1 min e escreve as linhas
  do `.env` ([como funciona](#modelo-da-câmara)). Fora de linha, cada gravação usa a sua, em
  `percecao/montagem.py`;
- intrínsecos em `camera_info.yaml` (opcionais; a perceção não precisa de calibração).

**Profundidade (RGB-D).** A profundidade da Astra Pro sai pelo driver Orbbec, numa imagem à parte:
`docker compose --profile rgbd build camera_rgbd` e `docker compose --profile rgbd up camera_rgbd`.
Converter a profundidade de um bag em nuvens de pontos:
`python -m percecao.profundidade --fonte data/<bag> --saida_dir data/nuvens`.

## Dados

| Gravação (em `data/`) | Data | Conteúdo |
|---|---|---|
| `passeio_20261120_091854/` | 20/11/2026 | **volta real com o ATLASCAR2**: 23 min, 41 804 imagens a 30 fps, cor e profundidade lado a lado (1280×480), e `telemetria.csv` (instante de cada imagem). Gravada por engano em vídeo AVI, e não em bag |
| `bags_ros2/g06_camtras_20261120_091854_volta/` | 20/11/2026 | a mesma volta convertida num bag ROS 2 em MCAP (cerca de 3 GB): imagem a cores comprimida (640×480, 30 fps), `camera_info` e `/tf_static` |
| `bags_ros2/g06_atlascar2_20261221_112741_percurso1/` | 21/12/2026 | **volta com os três sensores**: 11 min, 9 894 imagens a 15 fps (1280×720), pacotes do Velodyne e NovAtel; encoder e CAN sem mensagens. Há outra de 18 s (`…112651…`) |
| `bags_ros2/g02_camtras_20261104_*_percurso1/` | 04/11/2026 | bags MCAP de teste do sistema de aquisição |
| `passeio_20261104_160353/` | 04/11/2026 | vídeo de teste lado a lado (10 s) |
| `videos_teste/` | — | vídeos de câmaras traseiras usados no desenvolvimento |

As gravações não estão no repositório (vários GB): ficam no disco do grupo.

A volta de 20/11 foi convertida para bag com `tools/video_para_mcap.py`, que não precisa de ROS: cada
imagem a cores do AVI passa a `sensor_msgs/CompressedImage` em `/atlascar2/camera_tras/image_raw/compressed`,
com o instante da `telemetria.csv`, mais a `camera_info` (campo de visão de 66°) e o `/tf_static` com a pose do
`.env`. Os tipos das mensagens e o QoS vêm de um bag gravado no carro (`tools/ros2_esquemas.json`) e a pasta
leva o `metadata.yaml`, por isso reproduz-se com `BAG=bags_ros2/g06_camtras_20261120_091854_volta` e o perfil `reproduzir`:

```bash
python tools/video_para_mcap.py data/passeio_20261120_091854/viagem_lado_a_lado.avi \n    --telemetria data/passeio_20261120_091854/telemetria.csv \n    --saida data/bags_ros2/g06_camtras_20261120_091854_volta --metade esquerda
```

## Resultados

### Volta real de 20/11/2026

![Volta real com o ATLASCAR2](docs/img/desenho_volta_real.jpg)

Percurso da volta: [vídeo](docs/img/percurso_volta.mp4).

20 902 imagens (a metade a cores, a 15 fps, a taxa da câmara no carro), analisadas com o pipeline
completo. Figuras: `python tools/figura_grelha.py data/passeio_20261120_091854/rgb_camara_traseira.mp4 --instantes 15128 15506 15700`.

| Grandeza | Valor |
|---|---|
| Imagens com as duas linhas da faixa / com pelo menos uma | 6 % / 43 % (ruas urbanas, muitas sem marcas) |
| Veículos / peões / duas rodas por imagem (média) | 5,1 / 0,25 / 0,02 |
| Veículo na nossa faixa atrás do carro | 41 % do tempo (25 % a distância segura, 16 % perto, com a altura calibrada de 1,45 m; com 1,75 m eram 31 % e 10 %) |
| Mudança de faixa possível (perceção): esquerda / direita | 62 % / 77 % |
| Imagens com algum aviso | 35 % |
| Sinais reais vistos (verificados à mão) | 63 passagens; mais frequentes: lomba, trânsito proibido, contornar pela direita (D3a), STOP, estacionamento proibido, limites de velocidade |

![Grelha local e A* em três instantes da volta real](docs/img/grelha_instantes.png)

![Deteções por imagem](docs/img/volta_deteccoes.png)
![Distância ao veículo que segue atrás](docs/img/volta_distancia.png)

### Volta em MCAP de 11/12/2026 (velocidade do carro e TTC)

Volta de 22 min pelo campus (`g06_camtras_20261211_093216_volta5`, 20 306 imagens a 15 fps,
1280×720), processada imagem a imagem com a versão anterior e com a atual (mesmo YOLO11m a
1280 px). A volta não tem a velocidade verdadeira: foi usada a estimada pela câmara.

| Aviso (tempo total) | Antes | Agora |
|---|---|---|
| Veículo no ângulo morto (esquerda) | 389 s | 185 s |
| Veículo no ângulo morto (direita) | 90 s | 20 s |
| Veículo atrás (< distância mínima) | 267 s | 49 s |
| Peão atrás | 14 s | 14 s |

- A velocidade do carro ficou conhecida em 81 % das imagens (até ~32 km/h, incluindo as
  marcha-atrás à saída do parque); falta nos troços de asfalto encandeado ou na sombra.
- Os avisos retirados são, verificados à vista, carros estacionados ao longo das vias e nos
  parques. Os que ficam são sobretudo estacionados quando a velocidade é desconhecida ou o carro
  está quase parado (aí parado e "a seguir" não se distinguem pela câmara): a velocidade
  verdadeira de outro grupo resolve a primeira parte.
- O estado "atenção" do veículo atrás passou de 20 % para 3,6 % das imagens; não houve situações
  de perigo reais na volta (nenhum TTC ≤ 1 s confirmado).

### Verificação manual na volta

Sem anotação manual, verificou-se à mão o que o sistema dizia ter visto: as deteções de cada
sinal e de cada peão foram agrupadas no tempo (seguidas, no mesmo sítio, em ≥ 3 imagens) e de
cada grupo recortou-se a imagem com a maior caixa.

| | Grupos | Reais | Principais erros |
|---|---|---|---|
| Sinais (análise de 24/11) | 146 | 63 (43 %) | letras da legenda "Orbbec RGB" (30), costas de sinais (27), candeeiros (11), letras de um painel (7) |
| Sinais, com os novos filtros | 69 | 53 (77 %) | costas de sinais, candeeiros, o mesmo painel |
| Peões | 174 | 158 (91 %) | condutor do autocarro pelo para-brisas, ciclista e motociclista, sombras |

Filtros acrescentados em `percecao/pipeline.py`: ignorar a zona da legenda (`zona_legenda`), não
usar o `stop sign` do COCO quando há modelos de sinais treinados e confiança ≥ 0,5 no detetor de
sinais (`sinais_treinados.py`). Os valores "com os novos filtros" foram obtidos aplicando-os às
deteções gravadas; falta repetir a análise da volta com o código corrigido.

### Deteção de agentes

`tools/avaliar_volta.py` escolhe 150 imagens espalhadas pela volta e compara as deteções do sistema
com uma **referência independente** (YOLO11x a 1280 px, confiança ≥ 0,5; objetos com ≥ 20 px de
altura, IoU ≥ 0,5). Mede a concordância com esse modelo, não uma anotação manual: para isso,
`python tools/anotar.py` (parte das caixas da referência) e depois
`python tools/avaliar_volta.py <vídeo> --gt resultados/avaliacao_volta/gt_manual.json`.

| Grupo | Precisão | Recall | F1 |
|---|---|---|---|
| Veículos | 0,83 | 0,84 | 0,84 |
| Peões | 0,86 | 0,74 | 0,79 |
| Duas rodas (4 na referência; pouco representativo) | 1,00 | 0,25 | 0,40 |

As discordâncias concentram-se nas filas de carros estacionados, tapados uns pelos outros.

### Escolha do modelo

Medido na volta de 21/12, a 1280 px, num portátil com RTX 5060:

| Modelo | Tempo por imagem | Resultado na volta |
|---|---|---|
| YOLO11m, 32 bits | 23,5 ms | 17 avisos, todos reais |
| YOLO11m, 16 bits (o que se usa numa placa NVIDIA) | 17 ms (noutra medição, em que o de 32 bits levou 27 ms) | os mesmos 17 avisos |
| YOLO26m | 24,6 ms | os mesmos 17 avisos |
| YOLO11m em TensorRT, 16 bits | 7,7 ms | os mesmos 17 avisos |

- **YOLO26m:** não trocámos. Em 326 imagens, os dois concordam em 1936 objetos. Dos casos em que só um deteta,
  julgámos 60 de cada sem ver qual era: 34 certos em ambos. O YOLO26m dá menos falsos (3 contra 10), mas
  junta mais vezes vários carros numa caixa (23 contra 15).
- **TensorRT:** é a mesma rede compilada para a placa. Em 120 imagens, 1093 de 1096 objetos iguais. A análise
  completa passa de 71 para 55 ms por imagem (14 para 18 imagens/s): acima das 15 da câmara. A instalação dentro do Docker ainda
  não foi testada no carro.

### Sinais (modelos treinados pelo grupo)

| Modelo | Resultado |
|---|---|
| Detetor YOLO11s (GTSDB, 4 categorias) | precisão 0,97 · recall 0,99 · mAP50 0,991 |
| Classificador YOLO11n-cls (GTSRB, 43 tipos) | 97,1 % top-1 |
| Combinação GTSRB + 159 sinais portugueses | 93,9 % em 5 760 fotografias reais; reconhece ~115 sinais que o GTSRB não tem |

### Estabilidade do desenho

Pipeline completo nos 3 primeiros e nos 3 últimos minutos da volta (2 700 imagens cada), sem e com
a estabilização temporal (caixas, tipo e presença das linhas, divisória):

| Grandeza | 3 primeiros min | 3 últimos min |
|---|---|---|
| Tremor das caixas entre imagens (mediana, fração da altura) | 0,075 → 0,038 | 0,059 → 0,035 |
| Caixas que aparecem por minuto | 328 → 155 | 399 → 165 |
| Trocas do tipo da linha por minuto | 7,7 → 2,7 | 1,0 → 1,0 |
| Salto da divisória a 12 m (percentil 90) | 0,25 → 0,16 m | 0,21 → 0,11 m |

O tremor da câmara é pequeno (percentil 90 ≤ 1,4 px); a compensação do tremor e um filtro de Kalman
por linha foram testados e pioravam o alinhamento das linhas com a tinta.

## Métodos

### Modelo da câmara

Pinhole de chão plano, sem padrão de calibração: o campo de visão (66°) e a altura (1,45 m) dão a
escala, o horizonte a inclinação. Nos vídeos 640×480 desta câmara o horizonte é fixo (0,356 da
altura, medido na volta real: a câmara está fixa no carro). Daí sai a inclinação da câmara, cerca de
8° para baixo (`INCLINACAO_ATLASCAR2`), que não muda com a resolução: o nó ROS usa-a para calcular o
horizonte no fluxo a 1280×720 do `usb_cam` (222 px, 0,308 da altura), sem precisar de nova gravação
(`inclinacao_camara` no `params.yaml`). Em vídeos de outras câmaras o horizonte é estimado pela
mediana do ponto de fuga das retas da imagem (`horizonte_auto: true` no nó).

**Altura da câmara: medida e confirmada pela largura dos veículos.** Com a altura de 1,75 m as distâncias saíam
cerca de 28 % maiores (um autocarro a ~13 m aparecia a 17,5 m). Para um veículo visto de frente,
`altura = largura_real × (v_base − horizonte) / largura_px`, o que não depende da distância focal.
Com 4 425 carros (1,8 m) e 432 autocarros (2,55 m) na nossa faixa, o ajuste deu 1,39–1,48 m e o
horizonte a 171 px (0,356 da altura). Medida com fita métrica no carro, do chão ao centro da lente, a
altura é 1,45 m, o que confirma o ajuste; é o valor por omissão (`linhas.py`, `params.yaml`). Na
volta de 21/12 a câmara estava noutro sítio, a 1,72 m (ver abaixo), e é essa a pose do `.env`. Com esta altura, o veículo atrás na nossa faixa está a distância segura
em 25 % do tempo e perto em 16 % (antes 31 % e 10 %).

**Posição e orientação no carro (parte 2).** O modelo aceita a câmara fora do eixo do carro, rodada e
inclinada. Um grau de erro na inclinação são ~10 % na distância a 10 m, por isso a pose mede-se em
cada montagem com `tools/calibrar_montagem.py`, sem alvos: a tinta da estrada reflete mais no LiDAR e é clara
na imagem, e a pose certa é a que põe uma em cima da outra. A direção de marcha (matriz essencial) e as
arestas verticais entram como medidas independentes. Na volta de 21/12 deu x −1,26, y −0,63 e z 1,72 m,
guinada −10,2°, inclinação 9,5° e rolamento −7,0° (repetindo com metade das imagens de cada vez, a
diferença é de 7 cm e 0,4°). Os valores usados até então (x −0,50, y 0, z 1,45 m, sem rotação) são de
montagens anteriores.

![Calibração: a vermelho a tinta que o LiDAR vê, em cima da tinta da imagem](docs/img/calibracao_montagem.jpg)

### Linhas da faixa (`percecao/linhas.py`), método da Aula 5

| Passo | Aula 5 | Aqui |
|---|---|---|
| Vista de topo | `birdsEyeView` | IPM com chão plano |
| Marcas | `segmentLaneMarkerRidge` | ridge simétrico com contraste local (CLAHE) |
| Linhas | `findParabolicLaneBoundaries` | janelas deslizantes e parábolas por RANSAC |
| Rejeição | `validateBoundaryFcn`, `isOfMinLength` | curvatura, comprimento mínimo, força relativa |
| Tipo | `classifyLaneTypes` | contínua / tracejada pela cobertura |
| Faixa do carro | `leftEgoBoundary` / `rightEgoBoundary` | linha mais próxima de cada lado |
| Dashboard (ex. 4b) | triângulos | amarelo com 1 linha, vermelho sem nenhuma |
| Estatística (ex. 4a/4c) | estrutura por imagem | `linhas.csv` |

- **Só tinta:** uma candidata só é linha se for estreita (≤ 0,35 m), mais clara do que o asfalto
  dos **dois** lados (afasta bermas, calçada e riscas de passadeira) e organizada em traços de pelo
  menos 1,2 m. As barras das passadeiras e linhas de paragem saem da procura.
- **Passadeiras, guias de abrandamento e linhas de paragem:** confirmadas em 3 das últimas 5 imagens. As barras
  são procuradas pelo contraste com o chão ao lado, e não por um limiar para a imagem toda, que falhava nas
  lombas a contraluz. Passadeira: três ou mais barras paralelas com espaçamento regular; com só duas certas, as
  outras são procuradas onde a passadeira as teria (barras gastas ou apagadas pelo reflexo). Guias: barras
  transversais aos pares, quase coladas; linha de paragem: uma barra só, até 12 m e em marcha à frente. Uma
  barra com chão muito mais claro do lado de lá é um lancil e não conta. Com uma passadeira a menos de 9 m não
  nascem linhas da faixa novas.
- **No tempo:** cada linha é procurada perto de onde estava; uma posição muito diferente só é aceite
  se se repetir em 5 imagens (mudança de faixa real). O tipo só muda quando o outro ocupa 70 % das
  últimas 15 imagens; uma linha confirmada esbate-se quando deixa de ser vista.
- **Tracejadas:** desenhadas só nos traços que existem.
- **Sem linhas pintadas:** divisória estimada a partir do asfalto segmentado, sempre à esquerda do
  carro (circula-se pela direita); com o carro em calçada não se estima.

| Vídeo de teste | Duas linhas | Tipo certo (esq. / dir.) |
|---|---|---|
| Estrada de montanha com curvas | 99 % | 92 % / 99 % |
| Autoestrada com sol de frente | 97 % | 98 % / 99,5 % |

### Velocidade do carro (`percecao/egomovimento.py`)

A perceção precisa da velocidade do carro para distinguir um carro estacionado de um que nos segue
(os dois aparecem atrás, no mesmo sítio), para a regra dos 2 segundos e para a marcha-atrás. Vem,
por ordem:

1. **de outro sensor**: o ESKF 3D do G7 (`/localizacao/eskf3d/odom`, `twist.linear.x`) ou, sem
   ele, `std_msgs/Float32` em m/s (negativa em marcha-atrás) em `velocidade_topic`
   (`/atlascar2/velocidade`). Deixa de contar se não chegar durante `velocidade_timeout_s` (1 s).
   Na aplicação fora de linha, lê-se do bag se lá estiver (o ESKF 3D, o INSPVA da NovAtel, um
   `Float32` com "velocidade"/"speed" no nome, `Odometry` ou `TwistStamped`);
2. **da própria câmara**, enquanto não houver a verdadeira: o chão está parado, por isso, visto de
   cima (modelo de chão plano, entre 3 e 10 m atrás), desliza à velocidade do carro. O deslizamento
   mede-se por correlação de fase entre imagens seguidas, só com a textura do asfalto (a sombra do
   próprio carro, que acompanha a câmara, é tapada) e confirmado com a imagem de há duas. Uma
   correlação fraca (asfalto "lavado" pelo sol ou tapado pela sombra) dá velocidade desconhecida em
   vez de um valor errado. Desliga-se com `velocidade_visual: false`.

Com a velocidade, cada objeto tem a sua (velocidade do carro + velocidade de aproximação) e um
**movimento**: `parado`, `segue` (no nosso sentido), `contrario` ou desconhecido. Os parados e os de
sentido contrário não contam para o veículo atrás, o ângulo morto nem a mudança de faixa.

### Agentes, distância e TTC

YOLO11m (COCO) a 1280 px com rastreio ByteTrack: veículos, duas rodas (o condutor fundido na caixa)
e peões. O ID é o do ByteTrack, mas a caixa é a que o YOLO mediu: a do seguidor sai de um filtro que quase
não deixa mudar a proporção, e nos carros que entram pela borda ficava com metade da largura (mediana
0,52), logo na faixa errada. A distância vem da base da caixa no modelo de chão plano. O tempo até à
colisão:

- **pelo crescimento da caixa** (*looming*, independente da calibração): declive robusto
  (Theil-Sen) de ln(altura) numa janela de 1,2 s (em segundos, não em imagens: o mesmo a 15 ou a
  7 imagens/s), com a largura a crescer também, corrigido para o instante atual (o declive mede o
  meio da janela) e ignorando caixas cortadas pela borda;
- **cruzado com a distância**: velocidade de aproximação por declive robusto da distância em 2 s.
  Se a distância diz que o objeto se afasta, o crescimento era da caixa e não conta; se os dois
  concordam, usa-se a média;
- **em marcha-atrás**, os obstáculos parados aproximam-se à velocidade do carro: TTC = d / |v|.

**Perigo** com TTC ≤ 1 s em três atualizações seguidas (cinco se o LiDAR não confirmar o objeto), e só sai
com TTC > 1,5 s (não pisca). Os avisos de atenção só aparecem se durarem 0,3 s; os de perigo não esperam.
Um veículo que só o LiDAR vê conta como obstáculo, mas só como seguidor ou no ângulo morto se a câmara o
viu a andar há menos de 2 s, ou se a imagem estiver escura. Um carro cortado pela borda da imagem parece
acompanhar-nos mesmo que esteja estacionado: vale o movimento medido enquanto se via inteiro. Ao longe, na
nossa faixa, um veículo novo só conta depois de andarmos 8 m com ele lá. Um peão que fica para trás também
não dá aviso. As distâncias dos avisos e o TTC são ao para-choques, não à câmara. Para
mudar de faixa, um veículo ao lado com TTC ≤ 4 s já torna a manobra insegura. A distância mínima ao
veículo de trás é a regra dos 2 segundos com a velocidade dele (pelo menos 3 m); sem velocidade
nenhuma, 10 m. Sem GPU: `yolo11n.pt` a 640 px.

O desenho usa caixas estabilizadas no tempo (`percecao/estabilizar.py`: previsão a velocidade
constante, confirmação e memória curta); os dados, as mensagens e as métricas usam as caixas
medidas.

### Sinais

1. **Detetor** YOLO11s treinado no GTSDB (4 categorias).
2. **Classificador** YOLO11n-cls treinado no GTSRB (43 tipos, fotografias reais).
3. **Classificador português** YOLO11n-cls com os 159 sinais A/B/C/D do Regulamento de Sinalização
   do Trânsito (`treino/sinais_pt.py`), treinado com imagens sintéticas geradas a partir dos
   desenhos oficiais do Wikimedia Commons (créditos em `va_datasets/sinais_pt/creditos.csv`).

Nos tipos que o GTSRB conhece decide o GTSRB; nos restantes, o classificador português (confiança
≥ 0,80). O nome é votado ao longo do tempo e tem de ser da categoria do detetor; sem acordo fica o nome
genérico ("Sinal de proibição"): mais vale dizer menos do que dizer mal. Sem os modelos treinados fica um detetor clássico por cor e forma (`percecao/sinais.py`).
Treinar de novo: `python treino/treinar_sinais.py` e `python treino/sinais_pt.py`.

### Apoio ao estacionamento (RGB-D)

`python -m percecao.percecao3d`: plano do chão por RANSAC, obstáculos por DBSCAN e espaço livre
na retaguarda (Open3D), a partir das nuvens de pontos da profundidade.

## Aplicação fora de linha

O mesmo núcleo corre sem ROS nem Docker (Windows ou Linux, Python 3.12) para analisar gravações:
vídeo, pasta de imagens ou bag MCAP.

- **Janela:** `python -m percecao.gui` (ou o atalho criado com `python tools/criar_atalho.py`).
- **`main.py`:** escolher `FONTE` no bloco de configuração e executar, ou `python main.py [gravação]`.
- **Linha de comandos:** `python -m percecao data/<bag ou vídeo>` (`--help` para as opções).

Cada análise fica em `resultados/<gravação>_<data>/`: `deteccoes.csv`, `linhas.csv`,
`seguranca.csv`, gráficos e, se pedido, o vídeo anotado. No leitor, a barra do tempo marca os avisos e um
clique salta para esse instante; **espaço** reproduzir/pausa,
**A/D** recuar/avançar, **+/−** velocidade, **G** guias de estacionamento, **V** vista de topo,
**Q** sair. Dependências em `requirements.txt` (`pip install ".[app]"`).

## Estrutura do repositório

| Pasta / ficheiro | Conteúdo |
|---|---|
| `Dockerfile`, `compose*.yaml`, `.env` | imagem e serviços (estrutura do modelo da Aula 10) |
| `Dockerfile.rgbd` | imagem do driver de profundidade da Orbbec |
| `src/va_g06/` | nós `percecao`, `visualizador`, `reacao`, `sensores`, `camara_simulada`; launch; URDF da câmara e URDF comum do carro (`urdf/atlascar2.urdf.xacro`, com as malhas do G04); `config/` |
| `src/va_percecao_msgs/` | mensagens do grupo (`Agentes`, `Pavimento`, `EstadoSeguranca`, `Acao`, `Estacionamento`, `Manobras`, …) |
| `src/va_planeamento/` | grelha local e A* comuns a todos os grupos (sem alterações) |
| `src/va_g07/`, `docker/g07/` | do **G7** (GNSS/INS, CAN, encoder, ESKF 3D, rota): pacote e scripts dos sensores |
| `src/lidar_traseiro/` | do **G04** (Velodyne VLP-16): segmentação do solo e classificação de objetos |
| `percecao/` | núcleo de processamento e aplicação fora de linha; parte 2 em `fusao_lidar.py`, `estacionamento.py`, `manobras.py`, `localizacao.py`, `mapa.py` e `desenho_nav.py`; o G04 sem ROS em `lidar_g04.py` e `velodyne.py` (pacotes do VLP-16); a pose dos sensores em cada gravação em `montagem.py` e o relógio da câmara em `sincronizacao.py`; o aspeto da aplicação em `estilo.py`, `graficos.py` e `textos.py` |
| `main.py` | ponto de entrada da aplicação fora de linha |
| `modelos/` | modelos de sinais treinados pelo grupo (Git LFS); os YOLO base descarregam-se automaticamente |
| `treino/` | treino dos modelos de sinais |
| `tools/` | calibração da câmara e do Velodyne no carro (`calibrar_montagem.py`), verificação de um bag acabado de gravar (`verificar_gravacao.py`), resultados do G04 sem ROS num bag (`lidar_g04_offline.py`), conversão de vídeo para bag MCAP (`video_para_mcap.py`), métricas na volta real (`avaliar_volta.py`), anotação manual (`anotar.py`), figuras (`figura_manobras.py`: candidatas sobre dados reais), atalho da aplicação |
| `va_datasets/` | desenhos dos sinais portugueses (com créditos) e métricas dos treinos; GTSRB, GTSDB e Argoverse descarregam-se com `treino/dados_sinais.py` e `tools/descarregar_argoverse.py` |
| `entrega/` | documentos da Parte 1: plano de projeto, relatório e apresentação |
| `docs/img/` | figuras do README |
| `assets/` | ícones da aplicação fora de linha |
| `data/` | gravações (bags MCAP e vídeos) e a cache da aplicação; não vão para o GitHub ([Dados](#dados)) |
| `resultados/` | uma pasta por análise da aplicação fora de linha (gerada, não vai para o GitHub) |
| `.devcontainer/` | ambiente de desenvolvimento do VS Code na mesma imagem Docker |
| `.github/workflows/ci.yml` | integração contínua: constrói a imagem, corre os testes, arranca os nós com a câmara simulada e confirma que param em menos de 15 s |

## Limitações e trabalho futuro

- A distância é monocular (chão plano, horizonte fixo): serve para níveis de risco e erra em
  subidas e descidas. O horizonte foi medido na gravação a 640×480; a 1280×720 é calculado pela
  inclinação da câmara, assumindo o mesmo campo de visão de 66° nos dois modos da Astra Pro (a
  confirmar na primeira volta em direto: o horizonte desenhado deve coincidir com o fundo da estrada).
- A velocidade estimada pela câmara é aproximada (depende da altura e do horizonte, como a
  distância) e falha com o asfalto muito claro, na sombra do carro e nos troços mais rápidos
  (na volta 5, entre os 260 e os 340 s), ficando desconhecida. A do G7 substitui-a sempre que chega.
- **Parte 2:** na volta com os três sensores (21/12) o encoder e o CAN não enviaram nada e os nós não
  correram em direto: a validação é fora de linha. A deteção automática dos dois é posterior a essa volta e
  ainda não foi experimentada no carro. Falta uma volta com o ESKF do G7 e o volante a
  funcionar e com a perceção ligada no carro.
- O suporte da câmara tem folga: na volta de 21/12 rodou 2 a 3° entre o início e o fim, e na volta 5 mudou
  de posição a meio (~400 s), por isso as distâncias dessa volta são só indicativas.
- A câmara e o LiDAR só veem o chão a partir de ~2,2 m do para-choques: mais perto, o assistente
  de estacionamento conta com a memória (odometria) para os obstáculos baixos; os altos o LiDAR
  continua a ver. Os carros de série usam ultrassons nesses últimos metros.
- O G04 classifica peões e veículos só pelas dimensões. Os postes altos já não passam por peões
  (topo acima de 2,2 m), e com a câmara um "peão" que o YOLO não vê passa a obstáculo. Só com o
  LiDAR (fora do campo da câmara ou de noite), um pilarete com a altura de uma pessoa continua a
  passar por peão.
- A posição do para-choques (`x_para_choques`, −1,70 m), a do Velodyne (x e y, da calibração do G04) e
  a largura do carro devem ser confirmadas com fita métrica no carro.
- Na volta 5 não havia volante nem velocidade verdadeira: o ângulo das rodas veio da rotação vista
  pela câmara, que sobrestima as curvas apertadas (arbustos e paralaxe).
- O mapa HTML da volta precisa de internet para o fundo do OpenStreetMap; o minimapa e o PNG não.
- As métricas de deteção na volta são em relação a um modelo de referência; falta uma anotação
  manual.
- O classificador português foi treinado com imagens sintéticas; a 640×480 os sinais ao longe têm
  poucos píxeis.
