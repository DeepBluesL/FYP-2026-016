import unittest
import numpy as np
import torch
from uav_demo.direction_networks import DirectionRNN, DirectionGRU, DirectionTCN
from uav_demo.direction_prediction import encode_positions, legal_directions
from uav_demo.agent import restore_predictor
from uav_demo.vehicle import DIRECTIONS

class DirectionNetworkTests(unittest.TestCase):
    def test_training_records_the_actual_network_type(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from uav_demo.config import EnvConfig
        from uav_demo.prediction_data import split_route_seeds
        for cls in (DirectionRNN, DirectionGRU, DirectionTCN):
            with redirect_stdout(StringIO()):
                model, metrics = cls.fit(EnvConfig(car_route="random"),
                    split_route_seeds(10,start_seed=100000),epochs=1,device="cpu",
                    hidden_size=8,head_size=4,samples=20)
            self.assertEqual(metrics["model_type"], model.model_type)
            self.assertEqual(model.model_type, "direction_" + cls.architecture)

    def test_streaming_predictions_match_full_causal_network(self):
        torch.set_num_threads(1)
        for cls in (DirectionRNN, DirectionGRU, DirectionTCN):
            model=cls(hidden_size=8,head_size=4,samples=50).eval()
            positions=[(10,10),(10,11),(11,11)]
            with torch.no_grad():
                inputs=torch.tensor(encode_positions(positions,50)[None])
                logits,state=model._initial(inputs)
                torch.testing.assert_close(logits,model(inputs)[0][0,-1])
                for i in range(70):
                    positions.append((11+(i%3),12+(i%4)))
                    encoded=torch.tensor(encode_positions(positions,50)[None])
                    logits,state=model._step(encoded[:,-1],state.reshape(1,-1))
                    torch.testing.assert_close(logits[0],model(encoded)[0][0,-1],atol=1e-6,rtol=1e-5)

    def test_sampled_paths_match_full_forward_with_identical_random_numbers(self):
        for cls in (DirectionRNN, DirectionGRU, DirectionTCN):
            torch.manual_seed(7)
            model=cls(hidden_size=8,head_size=4,samples=30)
            positions=[(0,0),(0,1)]
            history=list(enumerate(positions))
            sequences=np.tile(np.array(positions)[None],(30,1,1))
            noise=model._gumbel_noise(4,torch.device("cpu"))
            with torch.no_grad():
                for k in range(4):
                    inputs=torch.tensor(np.stack([encode_positions(p,50) for p in sequences]))
                    logits=model(inputs)[0][:,-1]
                    legal=torch.tensor(legal_directions(sequences[:,-1],50))
                    direction=(logits.masked_fill(~legal,-torch.inf)+noise[k]).argmax(-1).numpy()
                    following=sequences[:,-1]+DIRECTIONS[direction]
                    sequences=np.concatenate((sequences,following[:,None]),axis=1)
            sampled=model.sample_positions(history,50,(4,))[0]
            np.testing.assert_array_equal(sampled,sequences[:,-1])
            restored=restore_predictor(model.export_state(),"cpu")
            np.testing.assert_array_equal(sampled,restored.sample_positions(history,50,(4,))[0])

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA")
    def test_cuda_graph_matches_direct_rollout(self):
        for cls in (DirectionRNN,DirectionGRU,DirectionTCN):
            model=cls(hidden_size=8,head_size=4,samples=40).cuda()
            for positions in ([(0,0),(0,1)],[(20,20),(21,20)],[(49,48),(49,49)]):
                history=list(enumerate(positions))
                with torch.no_grad():
                    inputs=torch.tensor(encode_positions(positions,50)[None],device="cuda")
                    logits,state=model._initial(inputs)
                    report=torch.tensor(positions[-1][0]*50+positions[-1][1],device="cuda")
                    expected=model._rollout_network(50,(0,1,4),report,logits,state).cpu().numpy()
                np.testing.assert_array_equal(model._sample_cells(history,50,(0,1,4)),expected)
