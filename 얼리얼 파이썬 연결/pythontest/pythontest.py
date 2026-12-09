from pythonosc import udp_client

# OSC 클라이언트 설정
ip = "192.168.219.103"  # 언리얼 엔진이 실행 중인 IP 주소
port = 8001  # 언리얼 엔진에서 설정한 수신 포트
client = udp_client.SimpleUDPClient(ip, port)

# OSC 메시지 전송
address = "/test"  # OSC 주소
message = 18.0  # 전송할 데이터
client.send_message(address, message)