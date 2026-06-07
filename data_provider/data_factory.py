from torch.utils.data import DataLoader

from data_provider.data_loader import Dataset_Custom, Dataset_Axis_Pooled


DATASETS = {
    "custom": Dataset_Custom,
    "axis_pooled": Dataset_Axis_Pooled,
}


def data_provider(args, flag):
    dataset_cls = DATASETS[args.data]
    timeenc = 0 if args.embed != "timeF" else 1
    shuffle = flag not in ["test", "TEST"]
    dataset = dataset_cls(
        args=args,
        root_path=args.root_path,
        data_path=args.data_path,
        flag=flag,
        size=[args.seq_len, args.label_len, args.pred_len],
        features=args.features,
        target=args.target,
        timeenc=timeenc,
        freq=args.freq,
        seasonal_patterns=args.seasonal_patterns,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        drop_last=False,
    )
    print(flag, len(dataset))
    return dataset, loader
