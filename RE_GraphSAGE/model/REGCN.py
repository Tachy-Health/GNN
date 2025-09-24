import torch
import torch.nn as nn
from layer import REGraphConv, RESAGEConv


class REGCN(nn.Module):
    def __init__(self,
                 g,
                 num_etypes,
                 R,
                 in_feats,
                 n_hidden,
                 n_classes,
                 n_layers,
                 activation,
                 dropout,
                 feats_dim_list,
                 use_sage=False):
        super(REGCN, self).__init__()
        self.g = g
        self.n_hidden = n_hidden
        self.num_layers = n_layers
        self.fc_list = nn.ModuleList([nn.Linear(feats_dim, in_feats, bias=True) for feats_dim in feats_dim_list])
        for fc in self.fc_list:
            nn.init.xavier_normal_(fc.weight, gain=1.414)

        self.layers = nn.ModuleList()
        GConv = RESAGEConv if use_sage else REGraphConv
        self.layers.append(GConv(num_etypes, R, in_feats, n_hidden, bias=False, activation=None, dropout=dropout, weight=False))
        for i in range(1, n_layers - 1):
            self.layers.append(GConv(num_etypes, R, n_hidden, n_hidden, activation=activation, dropout=dropout))
        # self.layers.append(GConv(num_etypes, R, n_hidden, n_classes, bias=False, dropout=dropout, weight=False))
        self.layers.append(GConv(num_etypes, R, n_hidden, n_hidden, bias=False, dropout=dropout, weight=False))
        self.out_lin = nn.Linear(n_hidden, 1)#nn.Linear(n_hidden, n_classes, bias=True)
        self.dropout = nn.Dropout(p=dropout)
        self.sigmoid = nn.Sigmoid()

    # def forward(self,g, features_list, e_feat):
    #     # 
    #     h = torch.zeros((self.g.num_nodes(), self.n_hidden))
    #     i = 0
    #     for fc, feature in zip(self.fc_list, features_list):
    #         h[i:i+feature.size(0)] = fc(feature)
    #         i += feature.size(0)

        
    #     h = self.layers[0](self.g, h, e_feat)

    #     ### h.grad_fn --> AddBackward0
    #     # print(f'h grad: {h.grad}')

    #     for l in range(1, self.num_layers):
    #         h = self.dropout(h)
    #         h = self.layers[l](self.g, h, e_feat)



    #     out = self.out_lin(h[:g.num_nodes('activity')])
    #     out = self.sigmoid(out)
    #     return out
        

    def forward(self, graph, features_list, e_feat, eweight=None):
        h = []
        for fc, feature in zip(self.fc_list, features_list):
            h.append(fc(feature))

        h = torch.cat(h, 0)
        # h = self.layers[0](self.g, h, e_feat)
        h = self.layers[0](graph, h, e_feat, eweight)

        for l in range(1, self.num_layers):
            h = self.dropout(h)
            # h = self.layers[l](self.g, h, e_feat)
            h = self.layers[l](graph, h, e_feat, eweight)

        # out = self.out_lin(h[:g.num_nodes('activity')])
        out = self.out_lin(h[graph.ndata['_TYPE']==0])
        out = self.sigmoid(out)
        return out,h
