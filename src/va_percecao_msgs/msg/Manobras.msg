# Manobras de mudanca de faixa: candidatas em Frenet, invalidadas pelo que vem atras (camara + LiDAR).
std_msgs/Header header        # frame base_link, instante da imagem
bool ativo                    # so com o carro a andar (v >= 1 m/s)
string fonte_estrada          # gnss (rota do G7) | camara (linhas vistas atras)
Candidata[] candidatas
int32 escolhida               # indice em candidatas (-1 = nenhuma valida)
