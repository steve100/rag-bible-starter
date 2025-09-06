
curl http://localhost:8000/health
curl http://localhost:8000/meta
curl http://localhost:8000/query?q=%22What%20are%20the%20Beatitudes?%22

curl http://localhost:8000/search?q=%22What%20are%20the%20Beatitudes?%22


curl http://localhost:8000/search?q=%22What%20are%20the%20Beatitudes?%22&k=3&canon=Gospels
curl http://localhost:8000/search?q=%22What%20are%20the%20Beatitudes?%22&k=3&canon=Rest_NT
curl http://localhost:8000/search?q=%22What%20are%20the%20Beatitudes?%22&k=3&canon=Torah
curl http://localhost:8000/search?q=%22What%20are%20the%20Beatitudes?%22&k=3&canon=Rest_OT




#rem '^(Torah|Rest_OT|Gospels|Rest_NT)$