# 90_prep.R: build the analysis sample exactly as methods_core.qmd (Run B, n = 55,081) and save it for the one-stage models
suppressPackageStartupMessages(library(data.table))
RR <- Sys.getenv("RR")
REG <- c(BF="West",BJ="West",CI="West",GH="West",GM="West",GN="West",LB="West",ML="West",MR="West",NG="West",SL="West",SN="West",TG="West",NI="West",
         ST="Central",AO="Central",CD="Central",CM="Central",GA="Central",TD="Central",
         BU="East",ET="East",KE="East",KM="East",MD="East",MW="East",MZ="East",RW="East",TZ="East",UG="East",ZM="East",ZW="East",
         LS="Southern",NM="Southern",SZ="Southern",ZA="Southern")
W <- rbind(fread(file.path(RR,"data/derived/women_disclosure.csv.gz")),
           fread(file.path(RR,"data/derived/women_disclosure_heldout.csv.gz")), fill=TRUE)
D <- W[!is.na(sought_any) & vtype!="none" & survey!="SN_2019_8B" & v012<=24]
D[, told_inf := mean(told!=sought_any, na.rm=TRUE) >= 0.01, by=survey]
D[told_inf==FALSE, told := NA]
D[, `:=`(w=d005/1e6, clus=paste(survey,v001), region=REG[country], agegrp=v012-20,
  educ=factor(fcase(v106==0,"none",v106==1,"primary",default="secondary+"),levels=c("none","primary","secondary+")),
  wealthq=v190, urban=as.integer(v025==1),
  marital=factor(fcase(v501%in%1:2,"current",v501==0,"never",default="former"),levels=c("current","former","never")),
  kids3=as.integer(children>=3),
  decisions2=fifelse(v501%in%1:2 & !is.na(decisions2), decisions2, 0),
  vtype=factor(vtype,levels=c("physical","sexual","both")),
  perp=factor(perp,levels=c("partner","nonpartner","both")),
  recent=fifelse(is.na(victim_12m),NA_integer_,as.integer(victim_12m)),
  inj_na=as.integer(is.na(injury)), injury=fifelse(is.na(injury),0,injury))]
D[, year := 1900 + mean(v008,na.rm=TRUE)/12, by=survey]
D[, stratum := paste(survey, v024, v025)]          # design stratum proxy: region x urban/rural within survey
stopifnot(nrow(D)==55081)
saveRDS(D, file.path(RR,"outputs/onestage/D.rds"))
# design-only description (no outcomes)
cat("women", nrow(D), "surveys", uniqueN(D$survey), "countries", uniqueN(D$country),
    "clusters", uniqueN(D$clus), "strata", uniqueN(D$stratum), "\n")
cat("zero/neg weights", D[w<=0,.N], "\n")
s <- D[w>0, .(n=.N, sd_logw=sd(log(w)), min=min(w), max=max(w)), by=survey]
print(summary(s$sd_logw)); print(s[order(-sd_logw)][1:5])
cat("missing in RHS vars:\n"); print(sapply(D[,.(agegrp,educ,wealthq,urban,marital,working,kids3,media,decisions2,justify,vtype,perp,recent,private)], function(x) sum(is.na(x))))
cat("told available surveys", D[!is.na(told), uniqueN(survey)], "women", D[!is.na(told),.N], "\n")
