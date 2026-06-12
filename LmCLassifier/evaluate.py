import argparse
import logging
import collections
try:
    from sklearn.metrics import classification_report
except ImportError:
    print("For a more interesting output, please install the sklearn library")
    def classification_report(X, Y):
        assert len(X) == len(Y)

        stats = collections.Counter()
        for i in range(len(X)):
            if X[i] == Y[i]:
                stats["correct"] += 1
            else:
                stats["errors"] += 1

            # Optionally, We can also store the confusion matrix
            stats[ "Confusion {} vs {}".format(X[i],Y[i]) ] += 1
        logging.debug("\n".join(["{}: {}".format(k,v) for k,v in stats.items()]))

        results={}
        results["correct"] = stats["correct"]
        results["total"] = stats["correct"] + stats["errors"]
        results["accuracy"] = stats["correct"] / results["total"]
        return results

if __name__ == '__main__':
    PARSER = argparse.ArgumentParser(description="Evaluates the performance of a classification output")
    PARSER.add_argument("-v", action='store_true', default=False, help="Turns on verbose information")
    PARSER.add_argument('ref', help='Reference input file')
    PARSER.add_argument('test', help='Test input file')
    args = PARSER.parse_args()

    if args.v:
        logging.basicConfig(format='%(levelname)s: %(message)s', level=logging.DEBUG)
    else:
        logging.basicConfig(format='%(levelname)s: %(message)s', level=logging.INFO)

    data={"ref":[], "test":[]}

    with open(args.ref) as f:
        data["ref"] = [ line.split()[0] for line in f ]

    # Primeiro verificar se o ficheiro é UTF-16 e converter para UTF-8 se necessário
    with open(args.test, "rb") as f:
        start = f.read(2)

        if start == b'\xff\xfe' or start == b'\xfe\xff':  # UTF-16
            print("Ficheiro UTF-16 detectado, a converter para UTF-8...")

            with open(args.test, "r", encoding="utf-16") as f:
                text = f.read()

            with open(args.test, "w", encoding="utf-8") as f:
                f.write(text)

        # agora ler normalmente em UTF-8
        with open(args.test, "r", encoding="utf-8") as f:
            data["test"] = [line.split()[0] for line in f]

    print(classification_report(data["ref"], data["test"]))