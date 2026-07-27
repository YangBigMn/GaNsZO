MODEL=${MODEL:-facebook/opt-1.3b}
#MODEL=${MODEL:-facebook/opt-6.7b}
#MODEL=${MODEL:-meta-llama/Meta-Llama-3.1-8B}
#MODEL=${MODEL:-Qwen/Qwen3-4B}
#MODEL=${MODEL:-roberta-large}
#MODEL=${MODEL:-facebook/opt-13b}
#MODEL=${MODEL:-facebook/opt-30b}
MODEL_NAME=(${MODEL//\// })
MODEL_NAME="${MODEL_NAME[-1]}"

BS=${BS:-16}
LR=${LR:-1e-5}
EPS=${EPS:-1e-3}
SEED=${SEED:-0}
TRAIN=${TRAIN:-1024}
DEV=${DEV:-512}
EVAL=${EVAL:-1024}
STEPS=${STEPS:-400}
EVAL_STEPS=${EVAL_STEPS:-100}
TRAINER=${TRAINER:-zo}
HESSIAN_SMOOTH=${HESSIAN_SMOOTH:-0.9}
PERTURB_TYPE=${PERTURB_TYPE:-Gaussian}
ADJUST_LM_HEAD=${ADJUST_LM_HEAD:-False}
LOGITS=${LOGITS:-False}
HMEZO_L=${HMEZO_L:-True}
MAX_LENGTH=${MAX_LENGTH:-2048}
STEP_INTERVAL=${STEP_INTERVAL:-1}
RANK_R=${RANK_R:-64}
RANK_L=${RANK_L:-64}
ZO_OPTIMIZER=${ZO_OPTIMIZER:-sgd}
ACTIVATION_SUBSPACE=${ACTIVATION_SUBSPACE:-False}
SKETCH_SUBSPACE=${SKETCH_SUBSPACE:-True}
SKETCH_OVERSAMPLE=${SKETCH_OVERSAMPLE:-0}
ACT_TOKEN_SAMPLE=${ACT_TOKEN_SAMPLE:-0}
ACT_EMA=${ACT_EMA:-False}
ACT_EMA_DECAY=${ACT_EMA_DECAY:-0.9}
STEP_INTERVAL_L=${STEP_INTERVAL_L:-100}
STEP_INTERVAL_R=${STEP_INTERVAL_R:-100}
MULTIPLE_SAMPLE=${MULTIPLE_SAMPLE:-False}
NUM_SAMPLES=${NUM_SAMPLES:-100}
MODE=${MODE:-ft}
GRAD_BS=${GRAD_BS:-4}
GRAPH=${GRAPH:-False}
EXTRA_ARGS=""
if [ "$MODE" == "prefix" ]; then
    EXTRA_ARGS="--prefix_tuning --num_prefix 5 --no_reparam --prefix_init_by_real_act"
elif [ "$MODE" == "lora" ]; then
    EXTRA_ARGS="--lora"
fi

TAG=mezo-$MODE-$STEPS-$BS-$LR-$EPS-$SEED-$TRAINER-$HESSIAN_SMOOTH-$PERTURB_TYPE-$STEP_INTERVAL-$RANK_R-$RANK_L-$GRAPH-$ZO_OPTIMIZER-$ACTIVATION_SUBSPACE-$SKETCH_SUBSPACE-$ACT_TOKEN_SAMPLE-$ACT_EMA-$STEP_INTERVAL_L-$STEP_INTERVAL_R-$MULTIPLE_SAMPLE-$NUM_SAMPLES-$SKETCH_OVERSAMPLE
#TAG=mezo-$MODE-$STEPS-$BS-$LR-$EPS-$SEED-zo_10_28_BB
#TAG=mezo-$MODE-$STEPS-$BS-$LR-$EPS-$SEED-zosvrg
TASK_ARGS=""
case $TASK in
    # For Copa, ReCoRD, SQuAD, DROP, we set --train_as_classification False; for others, set this flag to True
    WSC)
        TRAIN=1000
        DEV=500
        EVAL=1000
        ;;
    CB) # It has <1000 training examples. Only use 100 for dev
        TRAIN=144
        DEV=100
        ;;
    Copa) # It has <1000 training examples. Only use 100 for dev
        DEV=100
        TASK_ARGS="--train_as_classification False"
        ;;
    ReCoRD) 
        TASK_ARGS="--train_as_classification False"
        ;;
    DROP) 
        TASK_ARGS="--train_as_classification False"
        ;;
    XSum)
        TRAIN=10000
        DEV=500
        EVAL=1000
        TASK_ARGS="--train_as_classification False"
        ;;
    Alpaca)
        TRAIN=10000
        DEV=500
        EVAL=1000
        TASK_ARGS="--train_as_classification False --max_new_tokens 128"
        ;;
    SQuAD)
        TASK_ARGS="--train_as_classification False"
        ;;
esac

echo $TAG
echo "BS: $BS"
echo "LR: $LR"
echo "EPS: $EPS"
echo "SEED: $SEED"
echo "TRAIN/EVAL STEPS: $STEPS/$EVAL_STEPS"
echo "MODE: $MODE"
echo "GRAD_BS: $GRAD_BS"
echo "Extra args: $EXTRA_ARGS $TASK_ARGS"

python run.py \
    --model_name $MODEL \
    --task_name $TASK \
    --output_dir ./ckpt/$TRAINER/$TASK/$MODEL_NAME/$TAG --tag $TAG --train_set_seed $SEED --num_train $TRAIN --num_dev $DEV --num_eval $EVAL --logging_steps 1 \
    --max_steps $STEPS \
    --trainer $TRAINER \
    --hessian_smooth $HESSIAN_SMOOTH \
    --perturb_type $PERTURB_TYPE \
    --step_interval $STEP_INTERVAL \
    --rank_r $RANK_R \
    --rank_l $RANK_L \
    --zo_optimizer $ZO_OPTIMIZER \
    --activation_subspace $ACTIVATION_SUBSPACE \
    --sketch_subspace $SKETCH_SUBSPACE \
    --sketch_oversample $SKETCH_OVERSAMPLE \
    --act_token_sample $ACT_TOKEN_SAMPLE \
    --act_ema $ACT_EMA \
    --act_ema_decay $ACT_EMA_DECAY \
    --step_interval_l $STEP_INTERVAL_L \
    --step_interval_r $STEP_INTERVAL_R \
    --multiple_sample $MULTIPLE_SAMPLE \
    --num_samples $NUM_SAMPLES \
    --adjust_lm_head $ADJUST_LM_HEAD \
    --logits $LOGITS \
    --hmezo_l $HMEZO_L \
    --grad_bs $GRAD_BS \
    --graph $GRAPH \
    --load_float16 \
    --max_length $MAX_LENGTH \
    --learning_rate $LR --zo_eps $EPS --per_device_train_batch_size $BS --lr_scheduler_type "constant" \
    --load_best_model_at_end --eval_strategy steps --save_strategy steps --save_total_limit 1 \
    --eval_steps $EVAL_STEPS --save_steps $EVAL_STEPS \
    --train_as_classification \
    $EXTRA_ARGS \
    $TASK_ARGS \
    "$@"