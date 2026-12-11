# va_g07 — Grupo 07 (GNSS/INS e odometria)

Pacote do **Grupo 07** (repositório `G7-GNSS-e-Odometry`), integrado no projeto do G6 para a parte 2.
O código é o deles; as alterações para a integração são só estas:

- `va_g07/eskf3d_no.py`: parâmetro `publicar_tf` (TF `frame_local -> base_link`, no plano), ligado
  no compose com `frame_local: map`;
- `test/test_astar.py` passou a `test/test_astar_g07.py` (o nome chocava com o do planeador comum).

O que o G6 usa: `/localizacao/eskf3d/odom` (velocidade com sinal e rumo), `/localizacao/eskf3d`
(posição) e `/can/steering_angle` (ângulo das rodas, do script `docker/g07/can_direcao.py`).
Os scripts dos sensores (driver NovAtel, CAN, encoder) estão em `docker/g07/` e a sua configuração
no `.env` da raiz (`OEM7_*`, `CAN_*`, `ENCODER_*`). Serviços: `driver`, `can`, `encoder` e
`localizacao`, no perfil `gnss` do `compose.yaml`.
