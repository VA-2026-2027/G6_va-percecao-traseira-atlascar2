# Uma trajetoria candidata de mudanca de faixa (perfil lateral quintico em coordenadas de Frenet).
string lado                   # ficar | esquerda | direita (lado do CARRO)
float32 duracao               # s ate acabar a mudanca
bool valida
string motivo                 # porque foi invalidada (grupo e id do alvo, linha continua, obstaculo)
float32 custo                 # aceleracao lateral maxima + penalizacao (menor = melhor)
geometry_msgs/Point[] pontos  # no base_link, z = 0
