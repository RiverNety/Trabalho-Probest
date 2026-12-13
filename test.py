import pandas as pd
df = pd.read_csv("clientes/client01.csv")
print (df["rtt_download_sec"].quantile([0.5, 0.9, 0.95, 0.99]))

### quantil de X (0.5, 0.9, 0.95, 0.99)  eh o valor do dataset que o divide em X e 1-X partes