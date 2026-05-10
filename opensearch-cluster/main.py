from opensearchpy import OpenSearch

client = OpenSearch(
  hosts=[{"host": "localhost", "port": 9200}],
  http_auth=("admin", "Admin123!"),
  scheme="https",   # обязательно
  use_ssl=True,
  verify_certs=False
)

print("— PING —")
print(client.info())

print("\n— CLUSTER HEALTH —")
print(client.cluster.health())

print("\n— NODES —")
print(client.cat.nodes(format="json", h="name,ip,roles,master,heap.percent,cpu,node.role"))
