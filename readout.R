suppressPackageStartupMessages(library(mclust))
arg <- commandArgs(TRUE)
x <- as.matrix(read.csv(arg[1], header=FALSE))
jobs <- read.csv(arg[2])
rows <- list()
for (seed in unique(jobs$seed)) {
    set.seed(seed)
    gs <- jobs$K[jobs$seed==seed]
    # Above 20,000 spots, estimate the mixture on a fixed-size random subset.
    sub <- if(nrow(x)>20000) sample.int(nrow(x),10000) else seq_len(nrow(x))
    xx <- x[sub,,drop=FALSE]
    init <- if(nrow(xx)>2000) sample.int(nrow(xx),2000) else seq_len(nrow(xx))
    tree <- hc(xx[init,,drop=FALSE],modelName="VVV",use="SVD")
    for(g in gs) {
        f <- Mclust(xx,G=g,modelNames="EEE",initialization=list(hcPairs=tree,subset=init),verbose=FALSE)
        if(is.null(f)) { rows[[paste(seed,g,sep="_")]] <- rep(NA_integer_, nrow(x)); next }
        cl <- if(length(sub)==nrow(x)) f$classification else unlist(lapply(split(seq_len(nrow(x)), ceiling(seq_len(nrow(x))/20000)),function(s) predict(f,x[s,,drop=FALSE])$classification),use.names=FALSE)
        stopifnot(length(cl)==nrow(x))
        rows[[paste(seed,g,sep="_")]] <- cl
    }
}
write.csv(as.data.frame(rows,check.names=FALSE),arg[3],row.names=FALSE)
