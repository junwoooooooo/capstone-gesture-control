import argparse

from pythonosc import dispatcher, osc_server


def parse_args():
    parser = argparse.ArgumentParser(
        description='OSC 메시지를 받아서 출력한다. 언리얼 없이 전송을 확인할 때 쓴다.')
    parser.add_argument('--ip', default='127.0.0.1',
                        help='수신 IP (기본값: 127.0.0.1)')
    parser.add_argument('--port', type=int, default=8001,
                        help='수신 포트 (기본값: 8001)')
    return parser.parse_args()


def main():
    args = parse_args()

    disp = dispatcher.Dispatcher()
    disp.set_default_handler(lambda address, *values: print(address, *values))

    server = osc_server.BlockingOSCUDPServer((args.ip, args.port), disp)
    print(f'{args.ip}:{args.port} 에서 OSC 수신 대기 중입니다. 종료는 Ctrl+C.')

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()


if __name__ == '__main__':
    main()
