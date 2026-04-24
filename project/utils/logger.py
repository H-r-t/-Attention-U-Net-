import os


class Logger(object):

    def __init__(self, log_dir):
        # 确保目录存在
        os.makedirs(log_dir, exist_ok=True)
        self.log_dir = log_dir
        print(f"✓ Logger initialized, logs saved to: {log_dir}")

        # 初始化损失记录文件
        self.train_loss_file = os.path.join(log_dir, "train_loss.csv")
        self.val_loss_file = os.path.join(log_dir, "val_loss.csv")
        self.dsc_file = os.path.join(log_dir, "val_dsc.csv")

        # 写入表头
        with open(self.train_loss_file, 'w') as f:
            f.write("step,loss\n")
        with open(self.val_loss_file, 'w') as f:
            f.write("step,loss\n")
        with open(self.dsc_file, 'w') as f:
            f.write("step,dsc\n")

    def scalar_summary(self, tag, value, step):
        """记录标量值"""
        print(f"[Step {step}] {tag}: {value:.6f}")

        # 保存到对应的文件
        if tag == "loss":
            with open(self.train_loss_file, 'a') as f:
                f.write(f"{step},{value}\n")
        elif tag == "val_loss":
            with open(self.val_loss_file, 'a') as f:
                f.write(f"{step},{value}\n")
        elif tag == "val_dsc":
            with open(self.dsc_file, 'a') as f:
                f.write(f"{step},{value}\n")

    def image_summary(self, tag, image, step):
        """跳过图像记录"""
        pass

    def image_list_summary(self, tag, images, step):
        """跳过图像列表记录"""
        pass