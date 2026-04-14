python generate_pseudo.py --dataset gtea --feature 1048
python generate_pseudo.py --dataset gtea --feature 2048
python intersection_pseudo.py --dataset gtea
python main.py --action=train --dataset=gtea --split=3

python main.py --action=train --dataset=50salads --split=1
python main.py --action=train --dataset=50salads --split=2
python main.py --action=train --dataset=50salads --split=3
python main.py --action=train --dataset=50salads --split=4
.
python main.py --action=train --dataset=50salads --split=sp

