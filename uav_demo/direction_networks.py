"""Direction classifiers sharing the LSTM training and sampling protocol."""
import torch
from torch import nn
from torch.nn import functional as F

from .direction_prediction import DirectionPredictor, encode_positions
from .tcn_prediction import TemporalBlock


class DirectionNetworkPredictor(DirectionPredictor):
    architecture = "rnn"

    def __init__(self, hidden_size=128, head_size=64, samples=2000, sample_seed=0,
                 point="mode", radius=2.0):
        super().__init__(hidden_size, head_size, samples, sample_seed, point, radius)
        del self.lstm
        self.model_type = "direction_" + self.architecture
        if self.architecture == "tcn":
            self.encoder = nn.Sequential(*[
                TemporalBlock(4 if i == 0 else hidden_size, hidden_size, 3, 2**i)
                for i in range(4)
            ])
            self.receptive_field = 61
        else:
            recurrent = {"rnn": nn.RNN, "gru": nn.GRU}[self.architecture]
            self.encoder = recurrent(4, hidden_size, batch_first=True)

    def forward(self, inputs, state=None):
        if self.architecture == "tcn":
            output = self.encoder(inputs.transpose(1, 2)).transpose(1, 2)
            return self.head(output), None
        output, state = self.encoder(inputs, state)
        return self.head(output), state

    def _initial(self, inputs):
        if self.architecture != "tcn":
            logits, state = self(inputs)
            return logits[0, -1], state[0, 0]
        buffers = []
        value = inputs.transpose(1, 2)
        for block in self.encoder:
            residual = block.residual(value)
            for index in (0, 2):
                convolution = block.layers[index]
                padding = convolution.left_padding
                buffers.append(F.pad(value, (max(0, padding-value.shape[-1]), 0))[:, :, -padding:].flatten())
                value = block.layers[index+1](convolution(value))
            value = F.leaky_relu(value + residual)
        return self.head(value.transpose(1, 2))[0, -1], torch.cat(buffers)

    def _step(self, inputs, state):
        if self.architecture == "rnn":
            hidden = torch.tanh(F.linear(inputs, self.encoder.weight_ih_l0, self.encoder.bias_ih_l0)
                                + F.linear(state, self.encoder.weight_hh_l0, self.encoder.bias_hh_l0))
            return self.head(hidden), hidden
        if self.architecture == "gru":
            ir, iz, inn = F.linear(inputs, self.encoder.weight_ih_l0, self.encoder.bias_ih_l0).chunk(3, -1)
            hr, hz, hn = F.linear(state, self.encoder.weight_hh_l0, self.encoder.bias_hh_l0).chunk(3, -1)
            reset, update = (ir+hr).sigmoid(), (iz+hz).sigmoid()
            candidate = (inn + reset*hn).tanh()
            hidden = (1-update)*candidate + update*state
            return self.head(hidden), hidden
        value, offset, buffers = inputs, 0, []
        for block in self.encoder:
            residual = value if isinstance(block.residual, nn.Identity) else F.linear(
                value, block.residual.weight[:, :, 0], block.residual.bias)
            for index in (0, 2):
                layer = block.layers[index]
                conv, padding = layer.conv, layer.left_padding
                length = conv.in_channels * padding
                previous = state[:, offset:offset+length].reshape(-1, conv.in_channels, padding)
                window = torch.cat((previous, value.unsqueeze(-1)), dim=-1)
                buffers.append(window[:, :, 1:].flatten(1))
                taps = window[:, :, ::conv.dilation[0]].flatten(1)
                value = F.leaky_relu(F.linear(taps, conv.weight.flatten(1), conv.bias))
                offset += length
            value = F.leaky_relu(value + residual)
        return self.head(value), torch.cat(buffers, dim=1)

    def _rollout_network(self, grid_size, steps, report, logits, state):
        rows, illegal, moves = self._tables(grid_size, logits.device)
        flat = report.expand(self.samples)
        state = state.expand(self.samples, -1)
        logits = logits.expand(self.samples, -1)
        recorded = {0: flat}
        noise = self._gumbel_noise(max(steps), logits.device)
        for k in range(1, max(steps)+1):
            direction = (logits.masked_fill(illegal[flat], -torch.inf) + noise[k-1]).argmax(-1)
            flat = flat + moves[direction]
            recorded[k] = flat
            if k < max(steps):
                logits, state = self._step(rows[flat*4+direction], state)
        return torch.stack([recorded[k] for k in steps])

    @torch.no_grad()
    def _sample_cells(self, history, grid_size, steps):
        self.eval()
        device = next(self.parameters()).device
        inputs = torch.as_tensor(encode_positions([p for _, p in history], grid_size)[None], device=device)
        logits, state = self._initial(inputs)
        report = history[-1][1][0]*grid_size + history[-1][1][1]
        if device.type == "cuda":
            key = (grid_size, steps, str(device), tuple(p.data_ptr() for p in self.parameters()))
            if key not in self._graphs:
                self._graphs[key] = NetworkSamplingGraph(self, grid_size, steps, state)
            return self._graphs[key].run(report, logits, state)
        return self._rollout_network(grid_size, steps, torch.tensor(report, device=device), logits, state).numpy()


class DirectionRNN(DirectionNetworkPredictor):
    architecture = "rnn"
    model_type = "direction_rnn"


class DirectionGRU(DirectionNetworkPredictor):
    architecture = "gru"
    model_type = "direction_gru"


class DirectionTCN(DirectionNetworkPredictor):
    architecture = "tcn"
    model_type = "direction_tcn"


class NetworkSamplingGraph:
    def __init__(self, model, grid_size, steps, state):
        device = state.device
        self.report = torch.zeros((), dtype=torch.int64, device=device)
        self.logits = torch.zeros(4, device=device)
        self.state = torch.zeros_like(state)
        arguments = (grid_size, steps, self.report, self.logits, self.state)
        stream = torch.cuda.Stream(device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                model._rollout_network(*arguments)
        torch.cuda.current_stream(device).wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = model._rollout_network(*arguments)

    def run(self, report, logits, state):
        self.report.fill_(report)
        self.logits.copy_(logits)
        self.state.copy_(state)
        self.graph.replay()
        return self.output.cpu().numpy()


DIRECTION_NETWORKS = {"direction_lstm": DirectionPredictor, "direction_rnn": DirectionRNN,
                      "direction_gru": DirectionGRU, "direction_tcn": DirectionTCN}
