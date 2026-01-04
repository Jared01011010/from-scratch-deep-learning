import torch

from core.module import Module
from nn.linear import Linear
from nn.embedding import Embedding
from nn.lstm import LSTM



class Seq2SeqModel(Module):
    def __init__(self, config):
        super().__init__()

        vocab_size = config['vocab_size']
        in_dim = config['in_dim']
        hidden_dim = config['hidden_dim']
        num_layers = config['num_layers']
        use_b = config['use_bias']
        use_ln = config['use_layer_norm']
        drop_rate = config['drop_rate']

        self.num_layers = num_layers
        self.h_dim = hidden_dim

        self.embd = self.reg_module('Embedding()', Embedding(vocab_size, in_dim))
        self.lstm = self.reg_module('LSTM()', LSTM(in_dim, hidden_dim, num_layers, drop_rate, use_b, use_ln))
        self.W = self.reg_module('Linear()', Linear(hidden_dim, vocab_size))


    def forward(self, x):

        embds = self.embd(x)
        B, T, D = embds.shape

        h_prev = torch.zeros(B, self.num_layers, self.h_dim).to(x.device)
        c_prev = torch.zeros(B, self.num_layers, self.h_dim).to(x.device)
        rnn_out, _, _ = self.lstm(embds, h_prev, c_prev)

        out = self.W(rnn_out)
        return out
    

    def backward(self, out_grad):
        B, T, V = out_grad.shape

        rnn_out_grad = self.W.backward(out_grad)

        h_next_grad = torch.zeros(B, self.num_layers, self.h_dim).to(out_grad.device)
        c_next_grad = torch.zeros(B, self.num_layers, self.h_dim).to(out_grad.device)
        in_grad, _, _ = self.lstm.backward(rnn_out_grad, h_next_grad, c_next_grad)
        
        self.embd.backward(in_grad)
