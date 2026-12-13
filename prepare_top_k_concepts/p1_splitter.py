import pandas as pd
import argparse
import os

argparser = argparse.ArgumentParser(description='Membership Calculator Splitter')
argparser.add_argument('--outdir', type=str, default='memberships')
argparser.add_argument('--n-ranks', type=int, default=8)
argparser.add_argument('--csv', type=str, required=True)
args = argparser.parse_args()

if not os.path.exists(args.outdir):
    os.makedirs(args.outdir)

df = pd.read_csv(args.csv)
df['idx_pd'] = list(range(df.shape[0]))

n_rows = df.shape[0]
n_rows_per_rank = n_rows // args.n_ranks
for i in range(args.n_ranks):
    start = i * n_rows_per_rank
    end = start + n_rows_per_rank
    if i == args.n_ranks - 1:
        end = n_rows
    df_rank = df.iloc[start:end]
    df_rank.to_csv(args.outdir + '/rank_{}.csv'.format(i), index=False)

print('Done!')
