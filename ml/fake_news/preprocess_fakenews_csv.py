import os, argparse, pandas as pd
def load_and_label(path, label):
    df = pd.read_csv(path)
    if 'title' not in df.columns:
        raise ValueError('title column missing in ' + path)
    df = df[['title']].rename(columns={'title':'text'})
    df['label'] = label
    return df
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', default='data/fake_news.csv')
    args = ap.parse_args()
    files = {'gossipcop_fake.csv':'fake','gossipcop_real.csv':'real','politifact_fake.csv':'fake','politifact_real.csv':'real'}
    dfs = []
    for f,lbl in files.items():
        p = os.path.join(args.root, f)
        if os.path.exists(p):
            print('Loading', p)
            dfs.append(load_and_label(p, lbl))
        else:
            print('Missing', p)
    if not dfs:
        print('No files found.')
        return
    df = pd.concat(dfs).dropna().drop_duplicates()
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    df.to_csv(args.out, index=False)
    print('Saved', args.out, 'rows=', len(df))
if __name__ == "__main__": main()
